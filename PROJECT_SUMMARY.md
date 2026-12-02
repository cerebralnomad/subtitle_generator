# Subtitle Generator

## Goal

An offline desktop app that generates SRT subtitle files from MKV and MP4 video. Everything runs locally: no internet access is needed at runtime, including for the speech recognition model.

## Stack

| Concern | Choice |
|---|---|
| Language | Python 3.12 (system: 3.12.3) |
| Transcription | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2 Whisper) |
| Audio extraction | PyAV (bundled FFmpeg libraries, so no `ffmpeg` binary is needed) |
| SRT output | [srt](https://github.com/cdown/srt) library |
| GUI (phase 2) | Qt via PySide6 |
| Packaging (phase 3) | Flatpak |

Models are downloaded once during development/packaging and loaded from a local path at runtime, so the app never reaches the network.

Dev machine notes: Ubuntu, NVIDIA GTX 1050 available (CUDA may work for small/base models; CPU int8 is the safe default).

## Roadmap

### Phase 0: Setup (current)
- Project folder, `.venv`, `.gitignore`, this summary
- GitHub repository

### Phase 1: CLI (working)
- `subgen input.mkv [-o out.srt] [--model turbo] [--language en]`
- Extract audio track to 16 kHz mono with FFmpeg
- Transcribe with faster-whisper (VAD filtering on), write SRT
- Load model from a local directory; fail clearly if missing
- Keep core logic in an importable module so the GUI reuses it

### Phase 2: GUI (PySide6, first version working)
- Pick a video file (or drag and drop), choose model and language
- Progress bar driven by transcription segments; run work off the UI thread
- Save SRT next to the video or to a chosen path

### Phase 3: Flatpak
- Manifest on the KDE runtime (ships Qt) with Python deps as modules
- Bundle FFmpeg and the chosen Whisper model(s) in the package
- No network permission in `finish-args`

## Usage (GUI)

```sh
pip install -e '.[gui]'                   # once; adds PySide6-Essentials
subgen-gui                                # or: subgen-gui video.mkv
```

Pick or drop a video, then choose the model (turbo default, small faster), spoken language (English default, ~100 languages listed by English and native name, or detect automatically), optional translation to English, and audio track (Automatic shows which track it will use). The SRT goes next to the video unless you pick another path. Progress shows percent, audio position, elapsed time and ETA; Cancel stops within a few seconds. The window title shows the percentage and file while running, and a counter shows subtitles written so far. The last model and language are remembered. Help › Help (F1) opens the bundled user guide, `subgen/help.html`.

## Usage (CLI)

```sh
source .venv/bin/activate
pip install -e .                          # once
python tools/download_model.py turbo      # once, needs internet; saves to ./models
subgen video.mkv                          # writes video.srt next to the video
subgen video.mp4 -m small -o out.srt      # faster, for clear dialogue
subgen video.mkv -l fr                   # French; picks the French audio track ('-l auto' detects)
subgen video.mkv --list-tracks            # pick another audio stream with --audio-track N
subgen --list-models
```

Models are looked up by name in `$SUBGEN_MODELS_DIR`, `./models`, `~/.local/share/subgen/models` and `/app/share/subgen/models` (Flatpak), or `-m` can be a path. `--device cuda` needs the CUDA 12 cuBLAS and cuDNN 9 libraries, which aren't installed yet.

Model choice: `turbo` is the default (most accurate; ~2.7x real time on the dev machine, a 2h08m film took 48 min). `small` is about twice as fast and lighter on RAM but misses more lines, so it suits clear dialogue, quick drafts, older hardware and `--translate`. `subgen --help` explains this for users.

Audio defaults (learned from a full-movie test): English, the main track in that language (audio-description and commentary tracks are skipped), centre-weighted downmix for 5.1 so dialogue isn't buried, and no speech filter (`--vad` turns it on: faster, but it dropped battle-scene dialogue).

## Code layout

- `subgen/core.py`: audio decoding, transcription, SRT writing, language list (reused by the GUI)
- `subgen/models.py`: finding local models (never downloads); `MODEL_NOTES` holds the turbo/small advice shown in `--help` and the GUI
- `subgen/cues.py`: builds subtitle cues from word timestamps (start when speech starts, split at pauses, max 7 s, two lines of 42 chars)
- `subgen/progress.py`: elapsed/ETA clock shared by CLI and GUI, plus the terminal bar
- `subgen/cli.py`: command-line interface
- `subgen/gui.py`: PySide6 window; runs `core.transcribe` in a QThread with a cancel check
- `tests/`: `python -m unittest discover tests`
- `tools/download_model.py`: dev-time model download

## Status

- [x] Phase 0 setup started (venv created, no dependencies installed yet)
- [x] GitHub repo (github.com/cerebralnomad/subtitle_generator, GPL-3.0)
- [x] Phase 1 CLI: first version, tested on MKV and MP4 clips with the tiny model
- [x] Phase 2 GUI: first version, tested with the tiny model (run, cancel, multi-track MKV)
- [ ] Phase 3 Flatpak
