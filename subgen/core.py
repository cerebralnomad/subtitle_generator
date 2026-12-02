"""Transcription pipeline shared by the CLI and the GUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import srt

from .cues import CueOptions, finalize, group_words
from .models import DEFAULT_MODEL, resolve_model

SAMPLE_RATE = 16000

# progress(done_seconds, total_seconds, latest_text, subtitles_so_far)
ProgressCallback = Callable[[float, float, str, int], None]
# stage(description), called as each slow step begins
StageCallback = Callable[[str], None]
# cancel() -> True to stop; polled while decoding and transcribing
CancelCheck = Callable[[], bool]


class Cancelled(Exception):
    """Raised by transcribe() when its cancel check returns True."""


def languages() -> list[str]:
    """Whisper's spoken-language codes (ISO 639-1 where one exists)."""
    from faster_whisper.tokenizer import _LANGUAGE_CODES

    return list(_LANGUAGE_CODES)


def default_output(video: Path) -> Path:
    """Where the SRT goes when no path is given: next to the video."""
    return video.with_suffix(".srt")


@dataclass
class TranscribeOptions:
    model: str = DEFAULT_MODEL
    language: Optional[str] = "en"  # None = auto-detect
    task: str = "transcribe"  # or "translate" (to English)
    device: str = "cpu"
    compute_type: str = "default"  # int8 on CPU, float16 on CUDA
    beam_size: int = 5
    # Speech-detection filter. Faster, but drops lines shouted over loud music
    # or effects, so it is off by default.
    vad: bool = False
    audio_track: Optional[int] = None  # None = pick by language, skipping commentary/AD
    channels: str = "auto"  # see load_audio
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
    track: "AudioTrack"
    language: str
    language_probability: float
    duration: float


# ISO 639-2 codes in MKV/MP4 metadata -> Whisper's ISO 639-1 codes.
_LANG3 = {
    "eng": "en", "fre": "fr", "fra": "fr", "ger": "de", "deu": "de", "spa": "es",
    "ita": "it", "por": "pt", "dut": "nl", "nld": "nl", "rus": "ru", "jpn": "ja",
    "chi": "zh", "zho": "zh", "kor": "ko", "pol": "pl", "swe": "sv", "nor": "no",
    "dan": "da", "fin": "fi", "tur": "tr", "ara": "ar", "heb": "he", "hin": "hi",
    "cze": "cs", "ces": "cs", "gre": "el", "ell": "el", "hun": "hu", "ukr": "uk",
}
# Track titles that mean "not the main dialogue".
_SECONDARY = ("commentary", "description", "descriptive", " ad", "(ad)", "visually impaired")


@dataclass
class AudioTrack:
    index: int  # position among the file's audio streams
    codec: str
    channels: int
    language: Optional[str]  # ISO 639-1, or None if untagged
    title: str

    @property
    def secondary(self) -> bool:
        t = f" {self.title.lower()} "
        return any(k in t for k in _SECONDARY)

    def describe(self) -> str:
        lang = self.language or "und"
        desc = f"{self.index}: {self.codec}, {self.channels}ch, {lang}"
        return f"{desc} ({self.title})" if self.title else desc


def _lang_code(tag: Optional[str]) -> Optional[str]:
    if not tag or tag.lower() in ("und", "unk", "mul", "zxx"):
        return None
    tag = tag.lower()
    return _LANG3.get(tag, tag if len(tag) == 2 else None)


def audio_tracks(path: Path) -> list[AudioTrack]:
    import av

    with av.open(str(path)) as container:
        return [
            AudioTrack(
                index=i,
                codec=s.codec_context.name,
                channels=s.channels,
                language=_lang_code(s.metadata.get("language")),
                title=s.metadata.get("title", ""),
            )
            for i, s in enumerate(container.streams.audio)
        ]


def list_audio_tracks(path: Path) -> list[str]:
    return [t.describe() for t in audio_tracks(path)]


def choose_track(tracks: list[AudioTrack], language: Optional[str]) -> AudioTrack:
    """Pick the main-dialogue track in the wanted language, else the first main track."""
    if not tracks:
        raise ValueError("no audio tracks")
    main = [t for t in tracks if not t.secondary] or tracks
    if language:
        for t in main:
            if t.language == language:
                return t
    return main[0]


def _mix_to_mono(planes, names: list[str], mode: str):
    """Combine decoded channels into one dialogue-friendly mono signal.

    Film mixes put dialogue in the centre channel. A plain downmix blends it
    with music and effects from five other speakers, which is where speech
    detection and transcription lose lines, so by default we lean on the centre.
    """
    import numpy as np

    idx = {n: i for i, n in enumerate(names)}
    if mode != "mix" and "FC" in idx and len(names) > 2:
        mono = planes[idx["FC"]].copy()
        if mode == "auto":  # keep a little of the front pair for off-centre lines
            for n in ("FL", "FR"):
                if n in idx:
                    mono += 0.3 * planes[idx[n]]
        return mono
    use = [i for n, i in idx.items() if n != "LFE"] or list(range(len(names)))
    return planes[use].mean(axis=0)


def load_audio(
    path: Path,
    audio_track: int = 0,
    channels: str = "auto",
    cancel: Optional[CancelCheck] = None,
):
    """Decode one audio stream to 16 kHz mono float32 using PyAV.

    channels: "auto" (centre-weighted for surround, plain mix otherwise),
    "center" (centre channel only) or "mix" (equal downmix).
    """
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
        resampler = av.AudioResampler(format="fltp", layout=stream.layout.name, rate=SAMPLE_RATE)
        names = [c.name for c in stream.layout.channels]
        chunks = []
        # Mix each chunk down as it arrives: holding all six channels of a
        # two-hour film at once would take several GB of RAM.
        for n, frame in enumerate(container.decode(stream)):
            if cancel and n % 500 == 0 and cancel():
                raise Cancelled()
            for out in resampler.resample(frame):
                chunks.append(_mix_to_mono(out.to_ndarray(), names, channels))
        for out in resampler.resample(None):
            chunks.append(_mix_to_mono(out.to_ndarray(), names, channels))

    if not chunks:
        raise ValueError(f"No audio decoded from {path}")
    mono = np.concatenate(chunks)
    peak = float(np.abs(mono).max()) or 1.0
    if peak > 1.0:
        mono /= peak
    return mono.astype(np.float32)


# Phrases Whisper invents over music or silence (learned from YouTube captions).
_HALLUCINATIONS = (
    "thank you for watching", "thanks for watching", "please subscribe",
    "subtitles by", "subtitled by", "transcribed by", "amara.org", "captions by",
)


def _is_hallucination(seg, text: str, recent: list[str]) -> bool:
    low = text.lower()
    if any(h in low for h in _HALLUCINATIONS):
        return True
    # Unsure and probably not speech (stricter than Whisper's own cut-off).
    if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.7:
        return True
    # The same line three times running is a decoding loop, not dialogue.
    return len(recent) >= 2 and recent[-1] == recent[-2] == low and len(low) > 15


def transcribe(
    video: Path,
    options: TranscribeOptions,
    progress: Optional[ProgressCallback] = None,
    stage: Optional[StageCallback] = None,
    cancel: Optional[CancelCheck] = None,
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
    if cancel and cancel():
        raise Cancelled()

    tracks = audio_tracks(video)
    if options.audio_track is None:
        track = choose_track(tracks, options.language)
    elif options.audio_track < len(tracks):
        track = tracks[options.audio_track]
    else:
        raise ValueError(f"Audio track {options.audio_track} requested, but the file has {len(tracks)}")

    stage(f"Decoding audio track {track.describe()}")
    audio = load_audio(video, track.index, options.channels, cancel)
    duration = len(audio) / SAMPLE_RATE

    stage("Detecting speech" if options.language else "Detecting speech and language")
    segments, info = model.transcribe(
        audio,
        language=options.language,
        task=options.task,
        beam_size=options.beam_size,
        vad_filter=options.vad,
        word_timestamps=True,
        # Feeding each window's text into the next makes long films prone to
        # skipping or looping; independent windows are more robust.
        condition_on_previous_text=False,
    )

    stage("Transcribing")
    cues = []
    recent: list[str] = []
    for seg in segments:  # generator: transcription happens as we iterate
        if cancel and cancel():
            raise Cancelled()
        text = seg.text.strip()
        if _is_hallucination(seg, text, recent):
            text = ""
        recent = (recent + [text.lower()])[-3:]
        if not text:
            pass
        elif seg.words:
            cues.extend(group_words(seg.words, options.cues))
        elif text:  # no word timings (rare): fall back to the segment
            cues.extend(group_words([_SegWord(seg.start, seg.end, text)], options.cues))
        if progress:
            progress(min(seg.end, duration), duration, text, len(cues))

    subtitles = finalize(cues, options.cues)
    if progress:
        progress(duration, duration, "", len(subtitles))

    return TranscribeResult(
        subtitles=subtitles,
        track=track,
        language=info.language,
        language_probability=info.language_probability,
        duration=duration,
    )


def write_srt(subtitles: list[srt.Subtitle], path: Path) -> None:
    path.write_text(srt.compose(subtitles), encoding="utf-8")
