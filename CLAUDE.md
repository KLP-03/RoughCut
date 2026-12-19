# roughcut: rules for Claude sessions in this repo

This repo is **public on GitHub**. It holds code and generic templates only.

## Never commit client material
No footage, transcripts, slide decks, client style profiles, logos, edit lists, or renders.
Those live in the workspace on the T7: `/Volumes/T7 Shield/KLP Workspace` (see its CLAUDE.md).
`profiles/example.toml` is the only profile allowed in the repo.

## Branches and tests
- Graphics mode is built on the `graphics-mode` branch. Don't commit to `main` directly.
- Clean mode (`roughcut/clean`, `python -m roughcut.clean`) is built on the `clean-mode` branch, off `series-mode`.
  It is scored on James's own test take: `KLP Workspace/Projects/RoughCut Tests/<take>/answer_key.json`
  (run with `--key`). Rules changes should keep that scorecard and `tests/test_clean.py` passing.
- Comedy mode (`roughcut set.mp4 --comedy`, `roughcut/laughs.py`) is built on the `comedy-mode` branch, off `clean-mode`.
  Its tests (`tests/test_comedy.py`) use synthetic audio and fake laugh events only, never a model download.
  The PANNS laugh model is an optional extra (`pip install -e ".[comedy]"`); roughcut downloads its files itself
  into `~/panns_data` because panns-inference uses `wget`, which macOS doesn't have.
- All modes now live on the `dev` branch (pushed); new work goes there until it is merged into `main`.
- Stills finder (`roughcut stills FOLDER`, `roughcut/stills.py`): tests in `tests/test_stills.py` use synthetic
  pictures and tiny ffmpeg-made videos only. Its shot scoring (face sharpness, open eyes, movement) is meant to be
  shared by recap mode. Writing video files straight onto the T7 from Claude's Linux VM fails (the mount can't
  seek), so cut test pieces in the VM's home folder and copy them over.
- Recap mode (`roughcut recap CLIPS --song SONG`, `roughcut/recap.py`) reuses the stills scoring. librosa is an
  optional extra (`pip install -e ".[recap]"`); its tests skip without it. Tests use click tracks, never real songs.
- Recap mode design rule (from James): general editing rules and techniques live in the code with neutral
  defaults; anything specific to one project or one editor's taste comes from --prompt and --reference notes
  through Claude's style brief (reference.py). Don't hard-code one edit's choices as defaults.
- Keep the existing suite passing: `python -m unittest discover -s tests`
- New graphics code gets its own tests in `tests/test_graphics.py`. Don't edit existing tests to make them pass.
- James runs git himself from his Mac Terminal. Claude's shell on his Mac is a Linux VM that can't delete files,
  so running git there leaves lock files behind. Write files, then give James the git commands.

## How work is approved
Graphics mode is built in steps. After each step: stop, show the result, and wait for James to approve.
1. Step 0: prep (installs, folders, these files)
2. Step 1: transparency test (HyperFrames alpha export, Resolve placement, Text+ via scripting)
3. Step 2: style profile format and the Trimm profile
4. Step 3: graphics mode (transcript and slide matching, edit-list CSV, render)
5. Step 4: Resolve export onto the existing multicam timeline, plus a burned-in review MP4
6. Step 5: pilot on one module, then the remaining six
Current status is tracked in the workspace CLAUDE.md.

## Environment facts
- macOS 15.7, Apple Silicon. Python 3.12 venv in `.venv`. Node 24 (system, already installed).
- ffmpeg: Homebrew `ffmpeg-full` (has libass); `roughcut/__init__.py` prefers it automatically.
- HyperFrames is pinned in `graphics/package.json` and installed locally (`cd graphics && npm install`).
  Run it with `npx hyperframes ...` from `graphics/`. Telemetry is off (`npx hyperframes telemetry disable`;
  graphics code also sets `HYPERFRAMES_NO_TELEMETRY=1`). Its headless Chrome downloads to a user cache on first render.
- DaVinci Resolve Studio 21.0. Resolve scripts are run by James from Workspace > Console (Py3).
- Resolve units on a 1080x1920 timeline: Position X is in landscape units (x 1080/1920), Position Y x 1920/1080.
  Measured with a calibration grid; locked in `tests/test_roughcut.py`.
- Brand fonts (Playfair Display, Montserrat) are installed on the Mac.

## Rules
- Never modify, move, rename, or delete original footage, slide decks, or reference files.
- Only clean up temporary files Claude created and marked as safe to recreate.
- No paid services. Claude API use for slide matching is approved by James for SOAR.
- Say plainly what was tested and what still needs a real run on James's Mac or in Resolve.
- Writing style for anything James reads: no em dashes.
