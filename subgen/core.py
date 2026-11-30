"""Transcription pipeline shared by the CLI and (later) the GUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import srt

from .cues import CueOptions, finalize, group_words
from .models import resolve_model

SAMPLE_RATE = 16000

# progress(done_seconds, total_seconds, latest_text)
ProgressCallback = Callable[[float, float, str], None]
# stage(description), called as each slow step begins
StageCallback = Callable[[str], None]


@dataclass
class TranscribeOptions:
    model: str = "small"
    language: Optional[str] = None  # None = auto-detect
    task: str = "transcribe"  # or "translate" (to English)
    device: str = "cpu"
    compute_type: str = "default"  # int8 on CPU, float16 on CUDA
    beam_size: int = 5
    vad: bool = True
    audio_track: int = 0  # index among the file's audio streams
    threads: int = 0  # 0 = library default
    cues: CueOptions = field(default_factory=CueOptions)


@dataclass
class _SegWord:
    start: float
    end: float
    word: str


@dataclass
class TranscribeResult:
    subtitles: list[srt.Subtitle]
    language: str
    language_probability: float
    duration: float


def load_audio(path: Path, audio_track: int = 0):
    """Decode one audio stream of a media file to 16 kHz mono float32 using PyAV."""
    import av
    import numpy as np

    with av.open(str(path)) as container:
        streams = container.streams.audio
        if not streams:
            raise ValueError(f"{path} has no audio streams")
        if audio_track >= len(streams):
            raise ValueError(
                f"Audio track {audio_track} requested, but {path.name} has {len(streams)}"
            )
        stream = streams[audio_track]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray())
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray())

    if not chunks:
        raise ValueError(f"No audio decoded from {path}")
    audio = np.concatenate(chunks, axis=1).reshape(-1)
    return audio.astype(np.float32) / 32768.0


def list_audio_tracks(path: Path) -> list[str]:
    import av

    with av.open(str(path)) as container:
        out = []
        for i, s in enumerate(container.streams.audio):
            lang = s.metadata.get("language", "und")
            title = s.metadata.get("title", "")
            desc = f"{i}: {s.codec_context.name}, {s.channels}ch, {lang}"
            out.append(f"{desc} ({title})" if title else desc)
        return out


def transcribe(
    video: Path,
    options: TranscribeOptions,
    progress: Optional[ProgressCallback] = None,
    stage: Optional[StageCallback] = None,
) -> TranscribeResult:
    stage = stage or (lambda _msg: None)
    from faster_whisper import WhisperModel

    model_dir = resolve_model(options.model)
    compute_type = options.compute_type
    if compute_type == "default" and options.device == "cpu":
        compute_type = "int8"  # fastest on CPU; models ship as float16
    stage(f"Loading model '{options.model}'")
    model = WhisperModel(
        str(model_dir),
        device=options.device,
        compute_type=compute_type,
        cpu_threads=options.threads,
        local_files_only=True,
    )

    stage("Decoding audio")
    audio = load_audio(video, options.audio_track)
    duration = len(audio) / SAMPLE_RATE

    stage("Detecting speech" if options.language else "Detecting speech and language")
    segments, info = model.transcribe(
        audio,
        language=options.language,
        task=options.task,
        beam_size=options.beam_size,
        vad_filter=options.vad,
        word_timestamps=True,
    )

    stage("Transcribing")
    cues = []
    for seg in segments:  # generator: transcription happens as we iterate
        text = seg.text.strip()
        if seg.words:
            cues.extend(group_words(seg.words, options.cues))
        elif text:  # no word timings (rare): fall back to the segment
            cues.extend(group_words([_SegWord(seg.start, seg.end, text)], options.cues))
        if progress:
            progress(min(seg.end, duration), duration, text)

    subtitles = finalize(cues, options.cues)
    if progress:
        progress(duration, duration, "")

    return TranscribeResult(
        subtitles=subtitles,
        language=info.language,
        language_probability=info.language_probability,
        duration=duration,
    )


def write_srt(subtitles: list[srt.Subtitle], path: Path) -> None:
    path.write_text(srt.compose(subtitles), encoding="utf-8")
