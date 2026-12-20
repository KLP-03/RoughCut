# roughcut

https://github.com/user-attachments/assets/436764e0-653f-4183-b1f8-1f5838e51687

**Turn a long podcast, interview, or talk into framed, captioned vertical clips, plus editable timelines in DaVinci Resolve, with one command.**

roughcut transcribes your footage, has Claude pick the strongest moments, frames every shot for 9:16 (stacking two-person wide shots, following the face in close-ups), burns in captions, and builds a vertical timeline in Resolve for each clip where every framing decision is a normal Zoom and Position value you can adjust.

I built it because the slowest part of editing a podcast isn't the creative work. It's scrubbing an hour of footage for the 30 seconds worth sharing, then reframing every shot by hand. On my own client work, roughcut gets a clip about 75% of the way there, so my time goes to pacing, story, and polish.

## What you get

Run it on one video and you get a folder with:

| Output | What it's for |
| --- | --- |
| `clips/clip_01_vertical.mp4` | 1080x1920 clips, framed shot by shot, with burned-in captions, ready to review or post |
| `resolve_vertical_timeline.py` | Builds one framed vertical timeline per clip in DaVinci Resolve, with every shot's zoom and position editable |
| `roughcut.edl` | A 16:9 rough-cut timeline of the picks, for traditional editing |
| `README.md` | Each pick with its timestamp, hook, title, thumbnail text, and Claude's reason for choosing it |
| `clips/clip_01.srt`, `full_transcript.srt` | Captions per clip and for the whole video |
| `thumbnails/` | Three frame options per clip |
| `framing_debug/` | With `--debug-framing`: a marked-up still of every shot showing what was detected and why it was framed that way |

## How it works

1. **Transcribe locally.** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) runs Whisper on your machine, so footage never leaves it. ffmpeg decodes the audio, so any camera format works.
2. **Pick moments with Claude.** Claude reads the transcript and picks standalone moments with a strong hook and a complete ending. Its answer comes back through **structured outputs**, a JSON schema the response is guaranteed to match, and every pick is still checked for length, range, and overlap. If Claude is unavailable, a built-in heuristic scores moments on pacing, questions, hook words, specifics, and clean endings.
3. **Frame every shot.** ffmpeg finds each camera cut. OpenCV detects faces in five frames per shot, and a face only counts if it holds steady, sits in the upper frame, and is skin-toned, which filters out false hits on leaves, pockets, and patterns. Two faces far apart means a wide shot (stacked top and bottom). One large face means a close-up (cropped on the face). Unclear shots, like a face in profile, are matched to the most similar confident shot by comparing tiny grayscale stills, which reliably tells the cameras apart.
4. **Render and export.** ffmpeg renders each clip shot by shot with captions. roughcut also writes a Resolve script that rebuilds each clip as an editable timeline, converting the framing into Resolve's Inspector units.

### Getting Resolve's numbers right

In a vertical timeline, Resolve measures Position in landscape terms: one unit of Position X moves the image about 1.78 pixels, and one unit of Position Y moves it about 0.56. I measured this with a calibration grid at several zoom and position settings, confirmed the conversion doesn't change with zoom, and locked those measurements into the test suite. Clips are placed by asking Resolve where the previous shot actually ended, so timelines never have gaps.

## Setup

You need Python 3.10+ and ffmpeg. On a Mac:

```bash
brew install python@3.12 ffmpeg-full   # ffmpeg-full includes the library for burning in captions

git clone https://github.com/KLP-03/roughcut.git
cd roughcut
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .
```

roughcut automatically uses Homebrew's `ffmpeg-full` when it's installed. With the standard `ffmpeg`, everything works except burned-in captions.

### Sign in to Claude (optional)

For Claude-picked moments, sign in once with Anthropic's `ant` CLI. There's no API key to store:

```bash
brew install anthropics/tap/ant
ant auth login
```

roughcut picks up that sign-in automatically. An `ANTHROPIC_API_KEY` environment variable also works. With neither, roughcut uses its built-in heuristic and runs fully offline.

## Usage

```bash
roughcut podcast.mov --layout auto
```

Common options:

```bash
roughcut podcast.mov -n 8 --min 20 --max 45         # 8 clips, 20 to 45 seconds each
roughcut podcast.mov --start 1:15                    # skip the intro: only pick moments after 1:15
roughcut podcast.mov --layout auto --debug-framing   # save a marked-up still of every shot
roughcut podcast.mov --no-captions                   # render clips without burned-in captions
roughcut podcast.mov --model medium                  # more accurate transcription (slower)
roughcut podcast.mov --no-llm                        # heuristic only, fully offline
roughcut podcast.mov --transcript podcast_roughcut/transcript.json   # reuse a transcript and re-pick in seconds
```

Layouts: `center` (one speaker), `stack` (two people, top and bottom), and `auto` (decides shot by shot). Run `roughcut --help` for everything.

### Comedy mode

For stand-up sets, the audience is the best judge of what's funny, so comedy mode picks bits by laughter instead of by the transcript alone. Whisper leaves laughter out of the transcript, so roughcut listens for it in the audio.

```bash
pip install -e ".[comedy]"            # optional: the PANNS laugh model (adds PyTorch)
roughcut set.mp4 --comedy             # one set
roughcut sets_folder/ --comedy        # every video in the folder, each in its own output folder
```

- **Finding laughs.** [PANNS](https://github.com/qiuqiangkong/panns_inference) (Cnn14, trained on AudioSet) scores laughter, chuckles, giggles, applause and cheering in 1-second windows. The first run downloads the model (about 330 MB) to `~/panns_data`. Without the comedy extra, or with `--no-panns`, roughcut measures how loud the room gets in the gaps where no one is talking. Each laugh is sized small, medium or big against the rest of the set, so a quiet room and a hot room are judged fairly.
- **Picking.** Claude reads the transcript with a `[LAUGH 3.1s big]` line after every line that got a laugh. It starts each clip at the setup, prefers runs of tags that each land, and never ends mid-laugh. Without Claude, windows are ranked by total laughter, with a bonus for ending on a big laugh and a penalty for starting mid-laugh.
- **Keeping the payoff.** Each clip runs on through its last laugh (plus half a second, at most 2.5 seconds past the last word). Captions stop at the last word.
- **Output.** Everything above, plus a laugh section in `README.md` (laughs per minute, big laughs, the biggest laugh, and the laughs in each pick) and a marker on every laugh in each Resolve timeline, colored by size: green small, yellow medium, red big.

Comedy mode defaults to 3 clips of 15 to 60 seconds with center framing. Laugh scores are cached in `laughs.json`, so `--laugh-threshold 0.3` (default 0.2) re-runs in seconds. A file that fails in a batch is reported, and the rest carry on.

### Multicam mode

Comedy mode picks the bits; multicam mode cuts each one between cameras, the way an editor would: the main angle, the b-cam's view of the comic from the audience, and the audience laughing at that exact joke.

```bash
roughcut multicam "Comedy Sets_roughcut" --bcam "/path/to/bcam clips"
roughcut multicam "Comedy Sets_roughcut" --bcam bcam/ --board board.wav   # with a board feed
```

- **Sync by sound.** Every b-cam clip's audio is matched against the main recordings (both hear the room), to within a hundredth of a second. A clip shot during a break matches nothing and is left out. A crowd shot far from the speakers can match weakly; it still counts when it lands exactly between the b-cam clips recorded just before and after it, since cameras number their clips in order. The results are saved in `_work/sync.json`.
- **Labels.** Claude looks at each b-cam clip that covers a pick: the comic, the audience, or the room, and whether the faces in an audience shot are visibly reacting. Without Claude (`--no-llm`), every b-cam clip is treated as a comic angle and no audience shots are used.
- **The cut.** Each pick opens on the main angle. During a laugh it cuts to an engaged audience shot (in after the laugh starts, out before it dies), showing the real reaction to that joke. On a long stretch without laughs it cuts to a b-cam angle of the comic, from one pause between sentences to another. B-cam clips are usually short and spread through the night, so many laughs have no synced audience shot; then the reaction is borrowed from another audience shot, as editors do: picture only, the sound is still the real laugh. A borrowed shot never shows the comic who is on stage: Claude also sees a frame of each set's main angle, so it can recognise that comic in the audience (and if it can't tell who is on stage, no shot showing any performer is borrowed). Shots of the same set's audience come first, shots that show another of the night's performers last, and the same person never reacts twice in one clip. A borrowed reaction is matched to the size of the laugh it covers: a big laugh gets someone laughing hard, a small one a grin, judged from Claude's read of the shot and the laughter the b-cam itself heard (PANNS; `--no-panns` judges by the picture alone). The same audience member isn't used in two picks in a row, and is used sparingly across all the picks. `--synced-only` turns borrowing off. The cut never leaves a sliver of the main angle between two cutaways.
- **Vertical, following the comic.** The main angle is shot wide so the comic can move across the whole stage; every output is vertical. roughcut finds the comic in the main angle four times a second (a people detector, picking the person standing on stage over heads in the audience) and frames them like a camera operator would: the frame holds still while they stay near the middle, and glides to recentre (eased in and out) when they walk off it. Each return from a cutaway starts centred on them, since the cut hides the reframe. That smooth pan is in the preview MP4. In Resolve, each main-angle shot stays one clip (no reframe cuts), framed where the comic mostly is, and shots where they walk get a purple marker so you can Smart Reframe them.
- **Sound.** The main recording's audio by default. With `--board`, the board feed is the dialogue and the main camera's sound sits under it as the room, raised during audience shots so the laughs come through. The board is synced by sound too: one file for the whole night or one per set.
- **Output.** For each set: `NN_multicam.mp4` (a 1080x1920 preview of each pick), `multicam.json` (the plan) and `resolve_multicam_timelines.py`. In Resolve, each pick becomes a vertical timeline. V1 is roughcut's cut. V2 holds the whole main angle, and V3 and up hold each b-cam angle, synced and switched off, so you can swap any shot by hand. Audio is on A1 (with the board, the room is on A2). Laughs are yellow markers. Every audience shot with a visible reaction (the borrowed ones and the synced ones) is collected in a `roughcut multicam/Audience reactions` folder, with a marker on the reaction, so you can swap one in by hand. Log b-cam footage gets the S-Log3 LUT, as in recap mode. If the b-cam shots come out sideways (some Resolve versions ignore a camera's rotation flag), set `BCAM_ROTATE = 90` at the top of the script and run it again.

B-cam files longer than an hour are skipped (`--max-minutes` changes that), so a whole-night main recording sitting in the same folder is left out. A b-cam left rolling through a whole set, or several, syncs too: every set it holds is found. That's the easiest way to shoot for this mode: the more of each set the b-cam covers, the more laughs get their real reaction. Your footage is only read.

### Stills finder

Pulls the best photos out of event b-roll, ready to post: sharp faces, open eyes, no mid-swing hands.

```bash
roughcut stills Clips/                     # 15 stills from every clip in the folder, saved to Clips_stills/
roughcut stills Clips/ -n 10 --exposure 0.8  # 10 stills, a touch darker
roughcut stills a.mp4 b.mp4 --no-llm       # choose by score only
```

- **Color.** Sony S-Log3 footage is spotted automatically and converted to normal color with roughcut's own LUT (`--log slog3` forces it, `--log none` keeps the color as shot, `--exposure` brightens or darkens).
- **Scanning.** roughcut decodes only the camera's keyframes (about one every half second on most cameras), which is several times faster than reading every frame, and scores about one frame a second. Clips longer than 20 minutes are skipped as full recordings rather than b-roll (`--max-minutes`).
- **Scoring.** A frame is judged by how sharp the face is (measured inside the face, so a sharp background can't hide a soft face), whether the eyes are open, how big the face is, exposure and blown highlights. Frames without a face can still win if they are sharp.
- **The close look.** Around each strong moment roughcut reads every frame within a second either side and keeps the one with the sharpest face and the least movement around the person, so a hand mid-gesture doesn't smear the photo.
- **Picking.** Claude looks at contact sheets of the shortlist (12 frames a page, each with a close-up of the face), groups the frames by person, and chooses for expression, open eyes and composition. roughcut then enforces the variety itself: one photo per person, and only after everyone has one does anyone get a second. Without Claude, the best scores win, one photo per clip (`--per-clip`) and no near-duplicates.
- **Reruns.** Each clip's scan is saved in the output's `_work/scan` folder, so running again into the same output folder (say with a different `-n`) skips straight to the picking.
- **Output.** Full-resolution JPEGs (quality 95, full color detail) named by clip and time, `contact_sheet.jpg`, `stills.json` with the score and the reason for each pick, and `_work/shortlist.jpg` with every candidate. Your footage is only read.

### Recap mode

Cuts a folder of event b-roll to the beat of a song: no dialogue, just shots over music, with an end card.

```bash
pip install -e ".[recap]"                                   # the beat tracker (librosa)
roughcut recap Clips/ --song song.mp3 --end-card card.mp4   # 23 seconds of shots, then the card
roughcut recap Clips/ --song video.mp4 --length 15 --start 1:04 --cut bar
roughcut recap Clips/ --song song.mp3 --reference last_recap.mp4 "use its roll call and hand-offs" \
    --reference client_fave.mp4 "match its pace, ignore its color" \
    --prompt "worship night: the worship leader, hands raised, a full room"
```

- **Rules in the code, taste in your direction.** The code knows general editing rules and techniques; whether and how much to use each technique for a given project comes from your `--prompt` and references, so one tool cuts a comedy night, a worship service or a wedding differently. With neither, the defaults are neutral: single shots, no roll call, no hand-offs, about a quarter crowd, ending on the crowd.
- **References and direction.** `--reference` (repeat it for several) points at finished edits whose feel you want, each optionally followed by a note on what to take from it and what to leave. roughcut measures their pace (typical shot length and range, whether cuts sit on the music, whether they open with a fast flash of faces), and Claude looks at a frame from each of their shots. Together with `--prompt`, your direction in words, Claude writes a style brief: how often to show the audience, whether to open on the room, a roll call or not, how many host hand-offs, angle runs or single shots, cutting on the beat or the beat and snare, what to end on, whether to keep the event's order (story order: the shots run in the order they were filmed, by the camera's recording time, as when you ask it to follow the order of service), and moments to favor or avoid. Your prompt wins any disagreement. The brief steers the edit (it doesn't copy the reference) and also guides Claude's clip labels. It's saved in `_work/style.json`. With neither, the defaults below apply.

- **The song.** Any audio or video file (only its audio is used). roughcut finds the beats, the drum hits and the song's first drop, and opens a bar or so before the drop (`--start` to choose yourself, `--section loudest` for the loudest stretch instead). The music runs on under the end card and fades out.
- **The structure.** The room during the lead-in, then a roll call of the comics, a couple of frames each, rising into the drop (`--no-flash` to skip it). After the drop, shots are cut on the beat and on the snare, moving between the two: the snare's strong off-beat accents wherever the song puts them (halfway through the beat in a straight groove, a third and two thirds of the way in a swung one), never the lighter hi-hats or ghost notes, with lengths that vary around 0.8 seconds. `--cut beat`, `2beats` or `bar` cut on a fixed beat grid instead. Cut points are rounded to frames from the start of the edit, so they never drift.
- **The shots.** Every clip is scored like the stills finder does it, about twice a second, plus how much the person moves (the change around them, minus the change in the rest of the frame, so camera shake doesn't count). Each clip's own audio is scored for performing (speaking or singing) and for audience reactions (laughter, applause, cheering) with the PANNS model from comedy mode (`--no-panns` judges talking by loudness alone). Claude labels one frame from each clip (its biggest reaction, when there is one): stage, crowd, room or unusable, who is in it, how lively it looks, and for crowd shots whether faces are visibly reacting, which performer (if any) is sitting in it, and how full the room looks.
- **The editing rules.** These are general editing rules, not tuned to one show:
  - Stage shots come from stretches where the performer is speaking or singing, with action: a gesture or a move beats standing at the mic.
  - Crowd shots only where faces are clearly engaged, in whatever way fits the event: laughing, cheering, clapping, singing along, or hands raised with eyes closed in worship. Laughter or applause in the audio is a bonus, never a requirement, since a room in prayer is silent. Reactions are placed after stage shots that end as the room reacts (the line lands) or on a big gesture, so those moments make it in; it isn't a strict one-for-one.
  - Arrive late, leave early: every shot cuts in with its action or laugh already under way and out before it stops, so a laugh never visibly starts or dies on screen.
  - The room should look full of guests: crowd shots with a performer in the seats are only used when there aren't enough others, and then at least 8 shots away from that performer's stage shots.
  - No fixed rhythm: crowd reactions come at varying gaps, always with at least two stage shots between them, in the share the style asks for (`--crowd-share` to set it).
  - Host hand-offs (when the style asks for them): the scan counts the people in each frame. Moments with two people on stage, and the opening second of each performer's clip, go to Claude, which confirms the real hand-offs (a handshake, a hug, dap, the mic passed). They're placed through the edit, cut around the actual moment.
  - Angle runs (when the style asks for them): one moment from two or three framings back to back, the clip the camera rolled just before or after on the same person (after a hand-off, whoever was brought on), framed noticeably wider or tighter, working in from wide to close.
  - Spread the lineup: everyone gets a turn before anyone comes back for a new moment, never within 8 shots (angle runs are one moment, so they don't count); the same guests don't appear twice when other laughs will do; each clip is used once while there are fresh ones; the edit ends on a crowd reaction.
  - `--roll-call` always opens with the roll call, whatever the references and brief suggest; `--no-flash` never does.
  - No two runs cut the same: each run picks a seed that nudges shot lengths and choices between near-equal shots. The seed is printed and saved; `--seed N` repeats an edit you liked.
  - Without Claude every clip is a plain shot. Clips longer than 5 minutes (full recordings) are skipped.
- **Resolve.** `resolve_recap_timeline.py` rebuilds the recap in DaVinci Resolve from your original clips, for finishing by hand: a vertical 1080x1920 timeline, every shot on its planned frame (on the beat), the end card, the song on audio track 1, the S-Log3 conversion LUT on node 1 of each log shot, and markers (Red the drop, Blue every beat, Green each crowd reaction, Yellow each host hand-off). In Resolve: Workspace > Console > Py3, then `exec(open("<path>").read())`; it prints the exact line when the run ends.
- **Output.** `recap.mp4` (1080x1920, S-Log3 converted, the song and the end card), `recap.json` and `README.md` listing every shot (song time, clip, in point, length, who), and `_work/clips_*.jpg` contact sheets of what Claude saw.

### Building the timelines in DaVinci Resolve

1. Open your project in Resolve.
2. Go to **Workspace > Console** and choose **Py3**.
3. Paste the `exec(...)` line roughcut prints at the end of its run.

Resolve creates a bin with one 1080x1920 timeline per clip, named with its number and title. Single-person shots sit on V1. Stacked shots use V1 (bottom person, with audio) and V2 (top person). Every clip points to your original footage, so you can drag edges to add context, like the question before an answer.

## Tests

```bash
python -m unittest discover -s tests
```

The tests cover timecode math at common frame rates, clip selection rules, validation of Claude's picks and the fallbacks when Claude is unavailable, face filtering and camera matching, the Resolve unit conversion (from the calibration measurements), and end-to-end runs. Comedy mode's tests use synthetic audio and fake laugh events, so no model is downloaded: event thresholding and merging, laugh-to-line matching, end extension and its cap, the comedy ranking, a fake PANNS model, a batch with a broken file, and a full run. The stills finder's tests use made-up pictures and small test videos made by ffmpeg: sharp beats blurred, exposure penalties, log detection, keyframe scanning, the close look finding the sharp frame, movement, near-duplicates, Claude's pick mocked (with a top-up and a fallback), and full runs. Recap mode's tests use synthetic click-track songs and small ffmpeg test videos: downbeats, skipping a quiet intro, cut points that stay on the beat, shot windows, finding the first drop, cuts on the drum hits, movement that ignores camera shake, the roll call, talking and reactions from the audio, punchlines before reactions, arrive late and leave early, performers in the crowd spaced away from their stage shots, seeds, the sequencing rules (room first, the repeat gap, a crowd laugh last, gapless), Claude's labels mocked, and full renders with an end card. Multicam mode's tests use synthetic speech-like sound: syncing clips into the right recording (and leaving out one from a break), the camera-order rule for weak matches, audience shots that arrive late and leave early on the laugh, b-cam angles between sentences, unengaged crowds skipped, borrowed reactions (never the comic on stage, same set first, matched to the laugh's size, no one in two picks in a row, synced shots still preferred), a board feed synced, and a full run to a vertical preview and a Resolve script.

## Roadmap

- Show only the active speaker in wide shots, instead of stacking both
- A clean mode that removes filler words and retakes from long-form footage
- Animated captions and title cards rendered with [Remotion](https://www.remotion.dev/)
- Recap mode: a Resolve timeline with beat markers, and music videos (several angles shot to one song, synced by audio)
- Comedy mode: learn each venue's laugh threshold from a few hand-marked sets, and split a full show recording into one set per comic

## About

Built by James Hortman, a video producer and editor and former software engineer (BlackRock, FIS) who runs [Kingdom Lens Productions](https://kingdomlensproductions.com) in Atlanta.
