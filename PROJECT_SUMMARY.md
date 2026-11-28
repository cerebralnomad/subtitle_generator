# Subtitle Generator

## Goal

An offline desktop app that generates SRT subtitle files from MKV and MP4 video. Everything runs locally: no internet access is needed at runtime, including for the speech recognition model.

## Stack

| Concern | Choice |
|---|---|
| Language | Python 3.12 (system: 3.12.3) |
| Transcription | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2 Whisper) |
| Audio extraction | FFmpeg (system 6.1.1) or PyAV |
| SRT output | [srt](https://github.com/cdown/srt) library |
| GUI (phase 2) | Qt via PySide6 |
| Packaging (phase 3) | Flatpak |

Models are downloaded once during development/packaging and loaded from a local path at runtime, so the app never reaches the network.

Dev machine notes: Ubuntu, NVIDIA GTX 1050 available (CUDA may work for small/base models; CPU int8 is the safe default).

## Roadmap

### Phase 0: Setup (current)
- Project folder, `.venv`, `.gitignore`, this summary
- GitHub repository

### Phase 1: CLI
- `subgen input.mkv [-o out.srt] [--model small] [--language auto]`
- Extract audio track to 16 kHz mono with FFmpeg
- Transcribe with faster-whisper (VAD filtering on), write SRT
- Load model from a local directory; fail clearly if missing
- Keep core logic in an importable module so the GUI reuses it

### Phase 2: GUI (PySide6)
- Pick a video file (or drag and drop), choose model and language
- Progress bar driven by transcription segments; run work off the UI thread
- Save SRT next to the video or to a chosen path

### Phase 3: Flatpak
- Manifest on the KDE runtime (ships Qt) with Python deps as modules
- Bundle FFmpeg and the chosen Whisper model(s) in the package
- No network permission in `finish-args`

## Status

- [x] Phase 0 setup started (venv created, no dependencies installed yet)
- [x] GitHub repo (github.com/cerebralnomad/subtitle_generator, GPL-3.0)
- [ ] Phase 1 CLI
- [ ] Phase 2 GUI
- [ ] Phase 3 Flatpak
