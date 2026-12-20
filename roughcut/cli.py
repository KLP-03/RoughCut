"""Command line entry point: roughcut interview.mp4, roughcut set.mp4 --comedy, or roughcut sets_folder/ --comedy"""
import argparse
import json
import traceback
from pathlib import Path

from . import laughs as laugh_mod
from .export import grab_thumbnails, render_vertical, write_captions, write_edl, write_summary
from .resolve_export import write_resolve_script
from .media import probe
from .select import DEFAULT_MODEL, pick_moments
from .transcribe import load_transcript, transcribe

def parse_time(value: str) -> float:
    """Accept 90, 1:30, or 1:02:30 and return seconds."""
    parts = [float(x) for x in value.strip().split(":")]
    if len(parts) > 3:
        raise argparse.ArgumentTypeError(f"Use seconds, MM:SS, or HH:MM:SS, not {value}")
    secs = 0.0
    for part in parts:
        secs = secs * 60 + part
    return secs
def main(argv=None):
    import sys

    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] == "stills" and not Path("stills").exists():
        from .stills import main as stills_main
        return stills_main(args[1:])
    if args and args[0] == "recap" and not Path("recap").exists():
        from .recap import main as recap_main
        return recap_main(args[1:])
    if args and args[0] == "multicam" and not Path("multicam").exists():
        from .multicam import main as multicam_main
        return multicam_main(args[1:])
    p = argparse.ArgumentParser(prog="roughcut", description="Turn raw footage into a Resolve rough cut, captions, vertical clips, and thumbnail options.")
    p.add_argument("video", help="source video file, or a folder of videos (each gets its own output folder)")
    p.add_argument("-o", "--out", help="output folder (default: <video name>_roughcut)")
    p.add_argument("-n", "--clips", type=int, help="number of moments to pick (default 5, or 3 with --comedy)")
    p.add_argument("--min", type=float, default=15, help="shortest clip in seconds (default 15)")
    p.add_argument("--max", type=float, default=60, help="longest clip in seconds (default 60)")
    p.add_argument("--model", default="small", help="Whisper model: tiny, base, small, medium, large-v3 (default small)")
    p.add_argument("--language", help="force a language code, e.g. en")
    p.add_argument("--transcript", help="reuse an existing transcript JSON instead of transcribing")
    p.add_argument("--start", type=parse_time, default=0.0, help="only pick moments after this time (seconds, MM:SS, or HH:MM:SS)")
    p.add_argument("--end", type=parse_time, help="only pick moments before this time")
    p.add_argument("--llm-model", default=DEFAULT_MODEL, help=f"Claude model for picking moments (default {DEFAULT_MODEL})")
    p.add_argument("--no-llm", action="store_true", help="use only the built-in heuristic")
    p.add_argument("--no-render", action="store_true", help="skip rendering vertical clips")
    p.add_argument("--no-captions", action="store_true", help="do not burn captions into vertical clips")
    p.add_argument("--debug-framing", action="store_true", help="save a marked-up still of every shot to <out>/framing_debug")
    p.add_argument("--layout", choices=["center", "stack", "auto"], default="center", help="vertical framing: center (one speaker) or stack (two people, top and bottom)")
    p.add_argument("--no-thumbs", action="store_true", help="skip thumbnail frame grabs")
    p.add_argument("--comedy", action="store_true", help="stand-up sets: pick bits by audience laughter and keep each laugh in the clip")
    p.add_argument("--laugh-threshold", type=float, default=laugh_mod.THRESHOLD, help=f"comedy: how sure a window must be that the room is laughing, 0 to 1 (default {laugh_mod.THRESHOLD})")
    p.add_argument("--no-panns", action="store_true", help="comedy: use the loudness fallback instead of the PANNS laugh model")
    p.add_argument("--recaption", action="store_true", help="keep the existing picks; redo clip captions with word timing, re-render the clips and rewrite the Resolve script")
    p.add_argument("--laughs", help="comedy: reuse an existing laughs.json instead of detecting laughs")
    a = p.parse_args(args)
    if a.clips is None:
        a.clips = 3 if a.comedy else 5  # stand-up sets are short: a few strong bits beats many weak ones

    src = Path(a.video)
    if not src.exists() and Path(a.video.strip()).exists():
        src = Path(a.video.strip())  # dragging a file into Terminal adds a trailing space
        a.video = str(src)
    if not src.exists():
        raise SystemExit(f"Can't find {a.video!r}. Check the path (and that the drive is connected).")
    if src.is_dir():
        return run_batch(src, a)
    run_one(a.video, a, Path(a.out or f"{src.stem}_roughcut"))


VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mxf", ".mkv", ".avi", ".mts"}


def run_batch(folder: Path, a) -> int:
    """Every video in the folder gets its own output folder. One failed file is reported and the batch carries on."""
    if a.transcript or a.laughs:
        raise SystemExit("--transcript and --laughs are for one video; a batch makes (and reuses) one per video.")
    videos = sorted(v for v in folder.iterdir() if v.suffix.lower() in VIDEO_EXTS and not v.name.startswith("."))
    if not videos:
        raise SystemExit(f"No videos found in {folder}")
    root = Path(a.out or f"{folder.name}_roughcut")
    failed = []
    for k, v in enumerate(videos, 1):
        print(f"\n=== {k}/{len(videos)}: {v.name} ===")
        out = root / v.stem
        # Reuse this video's earlier transcript, so re-running a batch (say, with a new threshold) is quick.
        cached = out / "transcript.json"
        try:
            run_one(str(v), a, out, transcript=str(cached) if cached.exists() else None)
        except (Exception, SystemExit) as e:  # one bad file (no audio, unreadable) must not stop the others
            failed.append((v.name, str(e) or type(e).__name__))
            print(f"  FAILED: {v.name}: {e}")
            if not isinstance(e, SystemExit):
                traceback.print_exc()
    print(f"\nBatch done: {len(videos) - len(failed)} of {len(videos)} videos in {root}/")
    for name, err in failed:
        print(f"  failed: {name}: {err.splitlines()[0] if err else ''}")
    return 1 if failed else 0


def recaption(video: str, a, out: Path):
    """Same moments as last time, new word-timed captions, fresh vertical clips and Resolve script."""
    media = probe(video)
    picks = json.loads((out / "clips.json").read_text())
    clips = picks["clips"]
    segs = load_transcript(str(out / "transcript.json")) if (out / "transcript.json").exists() else []
    events = None
    if a.comedy and (out / "laughs.json").exists():
        events = laugh_mod.load(str(out / "laughs.json"))["events"]
        segs = laugh_mod.drop_laugh_words(segs, events)
    print(f"Source: {media.path}  (keeping {len(clips)} picks)")
    print("1/3 Word-timed captions")
    write_captions(segs, clips, out, video=video, model=a.model, language=a.language, laughs=events)
    print("2/3 Rendering")
    if not a.no_render:
        render_vertical(media, clips, out, burn_captions=not a.no_captions, layout=a.layout)
    print("3/3 Resolve script")
    resolve_script = write_resolve_script(clips, media, out)
    print(f"\nDone. {out}/")
    print(f'    exec(open("{resolve_script}").read())')


def run_one(video: str, a, out: Path, transcript: str | None = None):
    if getattr(a, "recaption", False):
        if not (out / "clips.json").exists():
            raise SystemExit(f"--recaption needs an earlier run's picks, and {out / 'clips.json'} isn't there.")
        return recaption(video, a, out)
    transcript = transcript or a.transcript
    media = probe(video)
    for sub in ("", "clips", "thumbnails"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    print(f"Source: {media.path} ({media.duration:.0f}s, {media.fps:.3f} fps, {media.width}x{media.height})")

    print("1/4 Transcribing")
    if transcript:
        segs = load_transcript(transcript)
    else:
        segs = transcribe(video, a.model, a.language)
        (out / "transcript.json").write_text(json.dumps({"segments": segs}, indent=2))
    if not segs:
        raise SystemExit("No speech found, so there is nothing to cut.")

    events, laugh_info = None, None
    if a.comedy:
        print("  Finding laughs")
        if a.laughs:
            laugh_info = laugh_mod.load(a.laughs, a.laugh_threshold)
            (out / "laughs.json").write_text(json.dumps(laugh_info))
        else:
            laugh_info = laugh_mod.detect(video, segs, out, a.laugh_threshold, use_panns=not a.no_panns)
        events = laugh_info["events"]
        before = len(segs)
        segs = laugh_mod.drop_laugh_words(segs, events)  # Whisper invents words during laughter
        st = laugh_mod.stats(events, media.duration)
        print(f"  {st['count']} laughs ({st['per_minute']}/min, {st['big']} big) by {laugh_info['method']}"
              + (f"; dropped {before - len(segs)} transcript line(s) heard inside laughs" if before > len(segs) else ""))
        if not segs:
            raise SystemExit("Every transcript line fell inside a laugh; try a higher --laugh-threshold.")

    print("2/4 Picking moments")
    end = a.end if a.end is not None else float("inf")
    window = [i for i, s in enumerate(segs) if s["start"] >= a.start and s["end"] <= end]
    if not window:
        raise SystemExit("No speech between --start and --end. Check the times.")
    if a.start or a.end is not None:
        print(f"  picking only from {segs[window[0]]['start']:.0f}s to {segs[window[-1]]['end']:.0f}s")
    offset = window[0]
    # Renumber the window from 0 so selection works on it alone, then map picks back to the full transcript.
    sub = [dict(segs[i], id=n) for n, i in enumerate(window)]
    clips = pick_moments(sub, a.clips, a.min, a.max, use_llm=not a.no_llm, model=a.llm_model, laughs=events)
    for c in clips:
        c["start_segment"] += offset
        c["end_segment"] += offset
        if c["end"] > media.duration:  # a laugh tail can't run past the end of the video
            c["end"] = round(media.duration, 3)
            c["duration"] = round(c["end"] - c["start"], 2)
    if not clips:
        raise SystemExit("No moments fit the --min/--max range. Try a wider range.")

    print("3/4 Writing timeline and captions")
    edl = write_edl(clips, media, out)
    write_captions(segs, clips, out, video=video, model=a.model, language=a.language, laughs=events)
    write_summary(clips, media, out, laughs=laugh_info)

    print("4/4 Rendering")
    if a.debug_framing:
        from . import framing
        framing.DEBUG_DIR = out / "framing_debug"
    if not a.no_render:
        render_vertical(media, clips, out, burn_captions=not a.no_captions, layout=a.layout)
    if not a.no_thumbs:
        grab_thumbnails(media, clips, out)
    resolve_script = write_resolve_script(clips, media, out)

    print(f"\nDone. {len(clips)} moments in {out}/")
    print(f"  Resolve timeline: {edl}")
    print(f"  Picks and thumbnail text: {out / 'README.md'}")
    print(f"  Framed vertical timeline for Resolve: in Workspace > Console (Py3), run")
    print(f'    exec(open("{resolve_script}").read())')


if __name__ == "__main__":
    main()
