"""Write the Resolve EDL, captions, vertical clips, and thumbnail frames."""
import json
from pathlib import Path

from .media import MediaInfo, frames_to_tc, has_filter, run_ffmpeg, seconds_to_frames, tc_to_frames
from .transcribe import to_srt, transcribe_window, words_to_srt


def write_edl(clips, media: MediaInfo, out: Path, title="roughcut", record_start="01:00:00:00") -> Path:
    """CMX3600 EDL. In Resolve: File > Import > Timeline > Import AAF, EDL, XML (keep the source clip in the media pool)."""
    fps = media.fps
    src_offset = tc_to_frames(media.start_tc, fps)
    rec = tc_to_frames(record_start, fps)
    name = Path(media.path).name
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    for i, c in enumerate(clips, 1):
        s_in = src_offset + seconds_to_frames(c["start"], fps)
        s_out = src_offset + seconds_to_frames(c["end"], fps)
        r_out = rec + (s_out - s_in)
        lines.append(f"{i:03d}  AX       B     C        {frames_to_tc(s_in, fps)} {frames_to_tc(s_out, fps)} {frames_to_tc(rec, fps)} {frames_to_tc(r_out, fps)}")
        lines.append(f"* FROM CLIP NAME: {name}")
        lines.append(f"* COMMENT: {c['title']}")
        lines.append("")
        rec = r_out
    path = out / "roughcut.edl"
    path.write_text("\n".join(lines))
    return path


def write_captions(segs, clips, out: Path, video: str | None = None, model: str = "small",
                   language: str | None = None, laughs: list | None = None) -> None:
    """Full transcript files, plus one SRT per clip. Clip captions use word timings so they match the video: taken
    from the transcript when it has them, otherwise from a quick word-timed transcription of just the clip. Falls
    back to the transcript's line timings only if that isn't possible."""
    (out / "full_transcript.srt").write_text(to_srt(segs) if segs else "")
    (out / "full_transcript.txt").write_text("\n".join(f"[{s['start']:.1f}] {s['text']}" for s in segs))
    for i, c in enumerate(clips, 1):
        srt = None
        clip_segs = segs[c["start_segment"] : c["end_segment"] + 1] if segs else []
        if clip_segs and all(s.get("words") for s in clip_segs):
            srt = words_to_srt(clip_segs, c["start"], c["end"])
        elif video:
            try:
                timed = transcribe_window(video, c["start"], c["end"], model, language)
                expected = sum(len(s["text"].split()) for s in clip_segs)
                got = lambda t: sum(len(s["words"]) for s in t)
                if expected and got(timed) < 0.6 * expected:
                    # Whisper sometimes stops early on a short window; try again without the silence filter
                    retry = transcribe_window(video, c["start"], c["end"], model, language, vad=False)
                    if got(retry) > got(timed):
                        timed = retry
                    if got(timed) < 0.6 * expected:
                        print(f"  clip {i}: word-timed pass caught {got(timed)} of ~{expected} words; check its captions")
                if laughs:
                    from .laughs import drop_laugh_words
                    timed = drop_laugh_words(timed, laughs)  # same clean-up as the full transcript
                (out / "clips" / f"clip_{i:02d}_words.json").write_text(json.dumps(timed, indent=1))
                srt = words_to_srt(timed, c["start"], c["end"])
            except ImportError:
                pass
            except (SystemExit, Exception) as e:  # an unreadable clip must not stop the run: use line timings
                print(f"  clip {i}: word-timed captions failed ({str(e).splitlines()[0] if str(e) else type(e).__name__}); using line timings")
        if srt is None:
            srt = to_srt(clip_segs, offset=c["start"])
        (out / "clips" / f"clip_{i:02d}.srt").write_text(srt)


LAYOUTS = {
    # One 9:16 slice from the middle of the frame. Best for a single speaker.
    "center": "[0:v]crop='min(iw,ih*9/16)':ih,scale=1080:1920:flags=lanczos,setsar=1[v]",
    # Left half on top, right half on the bottom, each 1080x960. Best for a two-person podcast.
    "stack": (
        "[0:v]split=2[l][r];"
        "[l]crop='min(iw,ih*9/8)':ih:0:0,scale=1080:960:flags=lanczos,setsar=1[top];"
        "[r]crop='min(iw,ih*9/8)':ih:'iw-min(iw,ih*9/8)':0,scale=1080:960:flags=lanczos,setsar=1[bottom];"
        "[top][bottom]vstack=inputs=2[v]"
    ),
}

from . import framing
def render_vertical(media: MediaInfo, clips, out: Path, burn_captions=True, layout="center") -> None:
    can_burn = burn_captions and has_filter("subtitles")
    if burn_captions and not can_burn:
        print("  Your ffmpeg build has no 'subtitles' filter; rendering clips without burned-in captions.")
    for i, c in enumerate(clips, 1):
        if layout == "auto":
            graph, plan = framing.auto_graph(media, c)
            c["framing"] = plan
            kinds = ", ".join(f"{m}" for _s, _e, m, _x in plan)
            print(f"  clip {i}: {len(plan)} framing section(s): {kinds}")
        else:
            graph = LAYOUTS[layout]
            c["framing"] = [(0.0, c["end"] - c["start"], layout, 0.5)]
        srt = out / "clips" / f"clip_{i:02d}.srt"
        if can_burn:
            # Stacked clips get captions in the middle, where the two shots meet.
            align = {"stack": "Alignment=5", "auto": "MarginV=45,Alignment=2"}.get(layout, "MarginV=70,Alignment=2")
            style = f"FontName=Arial,FontSize=13,Bold=1,Outline=2,Shadow=0,{align}"
            graph = graph[: -len("[v]")] + f"[pre];[pre]subtitles='{srt.as_posix()}':force_style='{style}'[v]"
        run_ffmpeg([
            "-ss", f"{c['start']:.3f}", "-i", media.path, "-t", f"{c['end'] - c['start']:.3f}",
            "-filter_complex", graph, "-map", "[v]", "-map", "0:a:0?",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-write_tmcd", "0",
            str(out / "clips" / f"clip_{i:02d}_vertical.mp4"),
        ])
        print(f"  rendered clip {i}/{len(clips)}")


def grab_thumbnails(media: MediaInfo, clips, out: Path, per_clip=3) -> None:
    for i, c in enumerate(clips, 1):
        span = c["end"] - c["start"]
        for k in range(per_clip):
            t = c["start"] + span * (k + 1) / (per_clip + 1)
            run_ffmpeg(["-ss", f"{t:.3f}", "-i", media.path, "-frames:v", "1", "-q:v", "2",
                        str(out / "thumbnails" / f"clip_{i:02d}_option_{k + 1}.jpg")])


def _mmss(sec: float) -> str:
    return f"{int(sec // 60)}:{sec % 60:04.1f}"


def write_summary(clips, media: MediaInfo, out: Path, laughs: dict | None = None) -> None:
    """clips.json plus a README.md of the picks. With laughs (comedy mode), the README adds the set's laugh numbers
    and the laughs inside each pick."""
    (out / "clips.json").write_text(json.dumps({"source": media.path, "fps": media.fps, "clips": clips}, indent=2))
    md = ["# roughcut picks", "", f"Source: `{Path(media.path).name}`", ""]
    if laughs is not None:
        from .laughs import stats
        st = stats(laughs["events"], media.duration)
        md += ["## Laughs", "",
               f"- **Laughs per minute:** {st['per_minute']} ({st['count']} laughs in {_mmss(media.duration)})",
               f"- **Big laughs:** {st['big']}",
               f"- **Biggest laugh:** " + (f"at {_mmss(st['biggest_at'])} ({st['biggest_len']}s)" if st["count"] else "none found"),
               f"- **Detected by:** {laughs['method']} (threshold {laughs['threshold']})", ""]
    for i, c in enumerate(clips, 1):
        md += [
            f"## {i}. {c['title']}",
            f"- **Time:** {c['start']:.1f}s to {c['end']:.1f}s ({c['duration']}s)",
            f"- **Hook:** {c['hook']}",
            f"- **Thumbnail text:** {c['thumbnail_text']}",
            f"- **Picked by:** {c['picked_by']}" + (f" ({c['why']})" if c["why"] else ""),
        ]
        if laughs is not None:
            items = [f"{_mmss(e['start'])} {e['size']} ({e['duration']}s)" for e in c.get("laughs", [])]
            md.append(f"- **Laughs:** " + (", ".join(items) if items else "none"))
        md.append("")
    (out / "README.md").write_text("\n".join(md))
