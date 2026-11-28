"""Command-line interface: subgen VIDEO [-o OUT.srt] [options]."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import __version__
from .core import CueOptions, TranscribeOptions, list_audio_tracks, transcribe, write_srt
from .models import ModelNotFoundError, available_models


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="subgen",
        description="Generate SRT subtitles from a video file, fully offline.",
    )
    p.add_argument("video", type=Path, nargs="?", help="input video (MKV, MP4, ...)")
    p.add_argument("-o", "--output", type=Path, help="output .srt (default: next to the video)")
    p.add_argument("-m", "--model", default="small",
                   help="model name in the models folder, or a path to one (default: small)")
    p.add_argument("-l", "--language", default="auto",
                   help="spoken language code such as en, de, ja (default: auto-detect)")
    p.add_argument("--translate", action="store_true", help="translate the speech into English")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                   help="cuda needs the CUDA 12 cuBLAS and cuDNN 9 libraries (default: cpu)")
    p.add_argument("--compute-type", default="default",
                   help="CTranslate2 compute type, e.g. int8, float16 (default: best for device)")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--no-vad", action="store_true", help="disable voice-activity filtering")
    p.add_argument("--audio-track", type=int, default=0, help="audio stream index (default: 0)")
    p.add_argument("--list-tracks", action="store_true", help="list the video's audio tracks and exit")
    p.add_argument("--list-models", action="store_true", help="list installed models and exit")
    p.add_argument("--max-cue-seconds", type=float, default=7.0,
                   help="longest time one subtitle stays on screen (default: 7)")
    p.add_argument("--max-line-chars", type=int, default=42,
                   help="wrap subtitles to two lines above this length (default: 42)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (default: auto)")
    p.add_argument("-f", "--force", action="store_true", help="overwrite an existing .srt")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress output")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_models:
        models = available_models()
        print("\n".join(models) if models else "No models installed. See tools/download_model.py")
        return 0

    if args.video is None:
        build_parser().error("the following arguments are required: video")

    video: Path = args.video
    if not video.is_file():
        print(f"error: {video} not found", file=sys.stderr)
        return 2

    if args.list_tracks:
        for line in list_audio_tracks(video):
            print(line)
        return 0

    output: Path = args.output or video.with_suffix(".srt")
    if output.exists() and not args.force:
        print(f"error: {output} already exists (use --force to overwrite)", file=sys.stderr)
        return 2

    options = TranscribeOptions(
        model=args.model,
        language=None if args.language == "auto" else args.language,
        task="translate" if args.translate else "transcribe",
        device=args.device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        vad=not args.no_vad,
        audio_track=args.audio_track,
        threads=args.threads,
        cues=CueOptions(
            max_duration=args.max_cue_seconds,
            line_chars=args.max_line_chars,
            max_chars=2 * args.max_line_chars,
        ),
    )

    def progress(done: float, total: float, text: str) -> None:
        pct = 100 * done / total if total else 100
        line = f"\r[{pct:5.1f}%] {fmt_time(done)} / {fmt_time(total)}  {text[:60]}"
        sys.stderr.write(line.ljust(100)[:100])
        sys.stderr.flush()

    start = time.monotonic()
    try:
        result = transcribe(video, options, None if args.quiet else progress)
    except ModelNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as e:  # decoding or model errors
        print(f"\nerror: {e}", file=sys.stderr)
        if args.device == "cuda" and ("cublas" in str(e) or "cudnn" in str(e).lower()):
            print("hint: the CUDA libraries are missing; run with --device cpu", file=sys.stderr)
        return 1

    write_srt(result.subtitles, output)
    if not args.quiet:
        elapsed = time.monotonic() - start
        sys.stderr.write("\n")
        print(
            f"Wrote {len(result.subtitles)} subtitles to {output}\n"
            f"Language: {result.language} ({result.language_probability:.0%}), "
            f"audio {fmt_time(result.duration)}, took {fmt_time(elapsed)}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
