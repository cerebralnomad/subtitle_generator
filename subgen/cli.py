"""Command-line interface: subgen VIDEO [-o OUT.srt] [options]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .core import CueOptions, TranscribeOptions, list_audio_tracks, transcribe, write_srt
from .models import ModelNotFoundError, available_models
from .progress import TerminalProgress, fmt_time


MODEL_HELP = """\
choosing a model:
  turbo  (default) Most accurate. Catches more lines in noisy scenes, accents
         and names. About 2.5x faster than real time on an 8-core CPU, so a
         2-hour film takes around 45-50 minutes. Needs about 3.5 GB of RAM for a film.
  small  About twice as fast as turbo and needs about 2 GB of RAM, but misses
         more lines. Pick it for clear dialogue (a sitcom, an interview, a
         lecture), for a quick draft, or on an older or low-memory computer.
         Also better than turbo with --translate.

  examples:
    subgen movie.mkv                  # turbo, English
    subgen episode.mkv -m small       # faster, fine for clean dialogue

  Install a model once with: python tools/download_model.py turbo
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="subgen",
        description="Generate SRT subtitles from a video file, fully offline.",
        epilog=MODEL_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("video", type=Path, nargs="?", help="input video (MKV, MP4, ...)")
    p.add_argument("-o", "--output", type=Path, help="output .srt (default: next to the video)")
    p.add_argument("-m", "--model", default="turbo",
                   help="model name (turbo, small, ...) or a path to a model folder; "
                        "see 'choosing a model' below (default: turbo)")
    p.add_argument("-l", "--language", default="en",
                   help="spoken language code such as en, de, ja, or 'auto' to detect (default: en)")
    p.add_argument("--translate", action="store_true", help="translate the speech into English")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                   help="cuda needs the CUDA 12 cuBLAS and cuDNN 9 libraries (default: cpu)")
    p.add_argument("--compute-type", default="default",
                   help="CTranslate2 compute type, e.g. int8, float16 (default: best for device)")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--vad", action="store_true",
                   help="skip non-speech with a speech filter: faster, but can drop lines "
                        "spoken over loud music or effects")
    p.add_argument("--channels", choices=["auto", "center", "mix"], default="auto",
                   help="surround audio: 'auto' favours the centre (dialogue) channel, "
                        "'center' uses only it, 'mix' is a plain downmix (default: auto)")
    p.add_argument("--audio-track", type=int, default=None,
                   help="audio stream number from --list-tracks (default: the main track in --language)")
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
        vad=args.vad,
        channels=args.channels,
        audio_track=args.audio_track,
        threads=args.threads,
        cues=CueOptions(
            max_duration=args.max_cue_seconds,
            line_chars=args.max_line_chars,
            max_chars=2 * args.max_line_chars,
        ),
    )

    display = None if args.quiet else TerminalProgress()
    try:
        result = transcribe(
            video,
            options,
            progress=display.update if display else None,
            stage=display.stage if display else None,
        )
    except ModelNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print(f"\ninterrupted after {fmt_time(display.elapsed()) if display else '?'}", file=sys.stderr)
        return 130
    except Exception as e:  # decoding or model errors
        print(f"\nerror: {e}", file=sys.stderr)
        if args.device == "cuda" and ("cublas" in str(e) or "cudnn" in str(e).lower()):
            print("hint: the CUDA libraries are missing; run with --device cpu", file=sys.stderr)
        return 1

    write_srt(result.subtitles, output)
    if display:
        display.finish()
        elapsed = display.elapsed()
        speed = result.duration / elapsed if elapsed else 0
        print(
            f"\nDone. Wrote {len(result.subtitles)} subtitles to {output}\n"
            f"Audio track: {result.track.describe()}\n"
            f"Language: {result.language}"
            + (f" (detected, {result.language_probability:.0%})" if options.language is None else "")
            + "\n"
            f"Audio length: {fmt_time(result.duration)}\n"
            f"Total time:   {fmt_time(elapsed)} ({speed:.1f}x real time)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
