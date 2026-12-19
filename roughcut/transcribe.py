"""Speech to text with faster-whisper, plus SRT helpers."""
import json
from pathlib import Path


SAMPLE_RATE = 16000

# Whisper tidies speech by leaving out "um" and "uh". Starting it off with a prompt full of fillers makes it
# write them down, which clean mode needs. Measured on a test take: 0 fillers transcribed without it, most with it.
FILLER_PROMPT = "Umm, let me think like, hmm... Okay, uh, here's what I'm, like, thinking. So, um, you know, I mean, basically."


def load_audio(path: str, sample_rate: int = SAMPLE_RATE, start: float = 0.0, duration: float | None = None):
    """Decode any video's audio to mono float32 with ffmpeg (16 kHz for Whisper; comedy mode's laugh model uses 32 kHz).

    We do this ourselves instead of letting faster-whisper use PyAV, because
    newer PyAV releases break faster-whisper's decoder, and ffmpeg reads every
    camera format (ProRes .mov, XAVC .mp4, MXF) reliably.
    """
    import subprocess

    import numpy as np

    from .media import require

    require("ffmpeg")
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        + (["-ss", f"{start:.3f}"] if start else []) + ["-i", path]
        + (["-t", f"{duration:.3f}"] if duration else [])
        + ["-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg couldn't read the audio in {path}:\n{proc.stderr.decode(errors='ignore').strip()}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise SystemExit(f"No audio track found in {path}")
    return audio


def transcribe(path: str, model_size: str = "small", language: str | None = None, device: str = "auto",
               words: bool = False, initial_prompt: str | None = None) -> list[dict]:
    """Segments as {id, start, end, text}; with words=True each segment also carries
    "words": [{"w", "start", "end"}] for timing graphics to the exact moment something is said."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise SystemExit("faster-whisper is not installed. Run: pip install -e .") from e
    audio = load_audio(path)
    print(f"  loaded {audio.size / SAMPLE_RATE / 60:.1f} minutes of audio")
    model = WhisperModel(model_size, device=device, compute_type="auto")
    kw = {"word_timestamps": True} if words else {}
    if initial_prompt:
        kw["initial_prompt"] = initial_prompt  # spellings of names and terms the speaker uses
    segments, _info = model.transcribe(audio, language=language, vad_filter=True, **kw)
    out = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            item = {"id": len(out), "start": round(seg.start, 3), "end": round(seg.end, 3), "text": text}
            # Whisper's own confidence: low logprob / high no-speech means it may have made the line up
            if getattr(seg, "avg_logprob", None) is not None:
                item["logprob"] = round(seg.avg_logprob, 3)
            if getattr(seg, "no_speech_prob", None) is not None:
                item["no_speech"] = round(seg.no_speech_prob, 3)
            if words:
                item["words"] = [{"w": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3),
                                  "p": round(w.probability, 3)}
                                 for w in (seg.words or []) if w.word.strip()]
            out.append(item)
        print(f"\r  transcribed {seg.end:7.1f}s", end="", flush=True)
    print()
    return out


def load_transcript(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text())
    segs = data["segments"] if isinstance(data, dict) else data
    out = []
    for i, s in enumerate(segs):
        seg = {"id": i, "start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip()}
        for k in ("logprob", "no_speech"):
            if k in s:
                seg[k] = s[k]
        if s.get("words"):
            seg["words"] = s["words"]  # kept when the transcript was made with word timings
        out.append(seg)
    return out


def srt_time(sec: float) -> str:
    ms = int(round(max(sec, 0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


_MODELS = {}


def transcribe_window(path: str, start: float, end: float, model_size: str = "small", language: str | None = None,
                      device: str = "auto", vad: bool = True) -> list[dict]:
    """Transcribe just start..end of a video with word timings, in source seconds. Used for clip captions: a short
    window is quick, and word timings put each caption on screen exactly when it is said."""
    from faster_whisper import WhisperModel

    key = (model_size, device)
    audio = load_audio(path, start=start, duration=end - start)  # read the audio first: no model load if it fails
    if key not in _MODELS:
        _MODELS[key] = WhisperModel(model_size, device=device, compute_type="auto")
    segments, _info = _MODELS[key].transcribe(audio, language=language, vad_filter=vad, word_timestamps=True,
                                               condition_on_previous_text=vad)
    out = []
    for seg in segments:
        words = [{"w": w.word.strip(), "start": round(w.start + start, 3), "end": round(w.end + start, 3)}
                 for w in (seg.words or []) if w.word.strip()]
        if words:
            out.append({"id": len(out), "start": round(seg.start + start, 3), "end": round(seg.end + start, 3),
                        "text": seg.text.strip(), "words": words,
                        "logprob": round(seg.avg_logprob, 3), "no_speech": round(seg.no_speech_prob, 3)})
    return out


def words_to_srt(segments: list[dict], start: float, end: float, max_words: int = 5, max_chars: int = 30,
                 max_gap: float = 0.6, max_len: float = 2.5, hold: float = 0.3) -> str:
    """Short social-style captions from word timings: a new caption at a sentence end, a pause, or when a line gets
    long. Each caption shows from its first word to its last (plus a short hold), so it never runs ahead of the
    speaker. Times are relative to the clip start; words outside start..end are left out."""
    lines, cur = [], []
    for seg in segments:
        for w in seg.get("words") or []:
            if w["end"] <= start or w["start"] >= end:
                continue
            ends = w["w"][-1:] in ".?!,"  # let a line take one more word rather than orphan a sentence's last
            if cur and (len(cur) >= max_words + ends
                        or len(" ".join(x["w"] for x in cur + [w])) > max_chars + 8 * ends
                        or w["start"] - cur[-1]["end"] > max_gap
                        or w["end"] - cur[0]["start"] > max_len
                        or cur[-1]["w"][-1:] in ".?!"
                        or (cur[-1]["w"][-1:] in ",;:" and len(cur) >= 3)):
                lines.append(cur)
                cur = []
            cur.append(w)
        if cur:
            lines.append(cur)
            cur = []
    caps = []
    for i, line in enumerate(lines):
        a, b = max(line[0]["start"], start), min(line[-1]["end"], end)
        nxt = lines[i + 1][0]["start"] if i + 1 < len(lines) else end
        b = max(b, min(b + hold, nxt, end))
        if b > a:
            caps.append({"start": a, "end": b, "text": " ".join(w["w"] for w in line)})
    return to_srt(caps, offset=start)


def to_srt(segments: list[dict], offset: float = 0.0) -> str:
    lines = []
    for n, seg in enumerate(segments, 1):
        lines += [str(n), f"{srt_time(seg['start'] - offset)} --> {srt_time(seg['end'] - offset)}", seg["text"], ""]
    return "\n".join(lines)