"""Clean mode: cut dead air, fillers and retakes from a talking-head recording, keeping all of the talk.

    python -m roughcut.clean VIDEO --out DIR [--pace teaching|social] [--transcript FILE] [--terms FILE]
                             [--key ANSWER_KEY]

Writes to DIR:
  transcript.json  word-timed transcript (made once; reused on later runs)
  cuts.csv         every cut, shortened pause and marker, with the reason
  clean.json       kept ranges and markers, for building the Resolve timeline
  resolve_clean_timeline.py  run in Resolve's console to build the cleaned timeline with markers
  scorecard.md     with --key: how the run did against a test recording's answer key

Nothing is uploaded and the video is only read.
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

from .audio import HOP, energy
from .edl import PACE, build
from .rules import decide
from .words import flatten


def duration_of(path: Path, rms) -> float:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, check=True).stdout.strip()
        return round(float(out), 3)
    except (subprocess.CalledProcessError, ValueError, FileNotFoundError):
        return round(len(rms) * HOP, 3)


def write_csv(result: dict, path: Path):
    rows = [{"start": c["start"], "end": c["end"], "length": round(c["end"] - c["start"], 2), "action": c["action"],
             "kind": c["kind"], "text": c["text"], "reason": c["reason"]} for c in result["cuts"]]
    rows += [{"start": m["time"], "end": m["time"], "length": 0, "action": "marker", "kind": m["kind"], "text": m["text"],
              "reason": m["reason"]} for m in result["markers"]]
    rows.sort(key=lambda r: r["start"])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["start", "end", "length", "action", "kind", "text", "reason"])
        w.writeheader()
        w.writerows(rows)


def run(video: Path, out: Path, pace: str = "teaching", transcript: Path | None = None, terms: str | None = None,
        model: str = "small", key: Path | None = None, media_path: str | None = None,
        script_path: str | None = None) -> dict:
    video, out = Path(video).expanduser().resolve(), Path(out).expanduser().resolve()
    if out == video.parent:
        raise SystemExit("Write the output to its own folder, not next to the source video.")
    out.mkdir(parents=True, exist_ok=True)
    tpath = Path(transcript) if transcript else out / "transcript.json"
    if not tpath.exists():
        from ..transcribe import FILLER_PROMPT, transcribe
        prompt = FILLER_PROMPT + (" " + terms if terms else "")
        print("1/3 Transcribing with word timings")
        segs = transcribe(str(video), model, "en", words=True, initial_prompt=prompt)
        tpath.write_text(json.dumps({"source": video.name, "model": model, "prompt": prompt, "segments": segs}, indent=1))
    segs = json.loads(tpath.read_text())
    segs = segs["segments"] if isinstance(segs, dict) else segs
    words = flatten(segs)
    print("2/3 Measuring the audio")
    rms = energy(str(video))
    dur = duration_of(video, rms)
    print("3/3 Deciding cuts")
    labels, _ = decide(words)
    result = build(words, labels, rms, dur, pace)
    cuts = [c for c in result["cuts"] if c["action"] == "cut"]
    shorts = [c for c in result["cuts"] if c["action"] == "shorten"]
    removed = sum(c["end"] - c["start"] for c in result["cuts"])
    summary = {"source": video.name, "pace": pace, "duration": dur, "removed": round(removed, 2),
               "kept": round(dur - removed, 2), "cut_count": len(cuts), "shorten_count": len(shorts),
               "marker_count": len(result["markers"])}
    (out / "clean.json").write_text(json.dumps({**summary, "source_path": str(video), "keep": result["keep"],
                                                "markers": result["markers"], "cuts": result["cuts"]}, indent=1))
    write_csv(result, out / "cuts.csv")
    from ..media import probe
    from .resolve import write_script
    fps = probe(str(video)).fps
    script = write_script({"keep": result["keep"], "markers": result["markers"]}, fps, media_path or str(video), out,
                          script_path)
    print(f"\n{video.name}: {dur:.0f}s -> {dur - removed:.0f}s. {len(cuts)} cuts, {len(shorts)} pauses shortened, "
          f"{len(result['markers'])} markers to review.")
    print(f"  Cut list: {out / 'cuts.csv'}")
    print(f"  Resolve: Workspace > Console > Py3, then\n    exec(open(\"{script_path or script}\").read())")
    if key:
        from .score import score, to_markdown
        sc = score(json.loads(Path(key).read_text()), words, {**result, "duration": dur}, rms, PACE[pace])
        (out / "scorecard.md").write_text(to_markdown(sc, summary))
        print(f"  Scorecard: {sc['passed']} of {sc['scored']} passed -> {out / 'scorecard.md'}")
        summary["score"] = sc
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m roughcut.clean", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True, help="folder for the transcript, cut list and timeline data")
    ap.add_argument("--pace", choices=sorted(PACE), default="teaching",
                    help="pause left at each cut: teaching 0.4s, social 0.2s")
    ap.add_argument("--transcript", help="use an existing word-timed transcript.json")
    ap.add_argument("--terms", help="names and terms to help spelling, e.g. 'Kingdom Lens Productions, DaVinci Resolve'")
    ap.add_argument("--model", default="small")
    ap.add_argument("--key", help="answer key JSON for a test recording; writes scorecard.md")
    ap.add_argument("--media-path", help=argparse.SUPPRESS)    # source path as Resolve sees it, if different
    ap.add_argument("--script-path", help=argparse.SUPPRESS)   # script path as Resolve sees it, if different
    a = ap.parse_args(argv)
    run(Path(a.video), Path(a.out), a.pace, Path(a.transcript) if a.transcript else None, a.terms, a.model,
        Path(a.key) if a.key else None, a.media_path, a.script_path)


if __name__ == "__main__":
    main()
