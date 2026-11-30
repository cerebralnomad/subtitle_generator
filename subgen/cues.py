"""Turn word-level timestamps into subtitle cues with sensible timing.

Whisper's segment timestamps are coarse and usually chain one segment's start
to the previous one's end, so a line can appear seconds before it is spoken.
Building cues from word timestamps keeps each cue on screen only while its
words are being said (plus a short linger), and splits long segments.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Iterable, Protocol

import srt


class Word(Protocol):
    start: float
    end: float
    word: str


@dataclass
class CueOptions:
    max_duration: float = 7.0  # seconds a single cue may stay on screen
    max_chars: int = 84  # per cue (two lines of 42)
    line_chars: int = 42  # wrap to two lines above this
    split_gap: float = 0.8  # a pause this long between words starts a new cue
    linger: float = 0.5  # keep a cue up this long after its last word...
    min_duration: float = 1.0  # ...and at least this long overall...
    min_gap: float = 0.05  # ...but never closer than this to the next cue
    max_word: float = 2.0  # clamp words Whisper stretches over a silence


@dataclass
class _Cue:
    start: float
    end: float
    text: str


def _clean_words(words: Iterable[Word], opts: CueOptions) -> list[tuple[float, float, str]]:
    out = []
    for w in words:
        text = w.word
        if not text.strip():
            continue
        start, end = w.start, max(w.end, w.start)
        # The first word after a pause often gets the pause glued onto it.
        if end - start > opts.max_word:
            start = end - opts.max_word
        out.append((start, end, text))
    return out


def _ends_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", "?", "!", "…"))


def group_words(words: Iterable[Word], opts: CueOptions) -> list[_Cue]:
    """Group one segment's words into cues."""
    cues: list[_Cue] = []
    cur: list[tuple[float, float, str]] = []

    def flush():
        if cur:
            text = "".join(t for _, _, t in cur).strip()
            cues.append(_Cue(cur[0][0], cur[-1][1], text))
            cur.clear()

    for start, end, text in _clean_words(words, opts):
        if cur:
            gap = start - cur[-1][1]
            new_len = len("".join(t for _, _, t in cur).strip()) + len(text)
            too_long = end - cur[0][0] > opts.max_duration or new_len > opts.max_chars
            # Prefer breaking after a sentence once the cue has some substance.
            sentence_break = _ends_sentence(cur[-1][2]) and cur[-1][1] - cur[0][0] > 2.5
            if gap >= opts.split_gap or too_long or sentence_break:
                flush()
        cur.append((start, end, text))
    flush()
    return cues


def wrap(text: str, line_chars: int) -> str:
    """Split text into two balanced lines if it is longer than line_chars."""
    if len(text) <= line_chars:
        return text
    words = text.split()
    best, best_score = text, None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        score = max(len(a), len(b))
        if best_score is None or score < best_score:
            best, best_score = f"{a}\n{b}", score
    return best


def _has_words(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def drop_junk(cues: list[_Cue]) -> list[_Cue]:
    """Remove punctuation-only cues and decoding loops.

    Whisper sometimes repeats one sentence over and over inside a single
    segment (usually over music). A longer line repeated back to back is
    kept once; short exclamations ("Hey!") may genuinely repeat, so they stay.
    """
    out: list[_Cue] = []
    for cue in cues:
        if not _has_words(cue.text):
            continue
        if out and len(cue.text) > 15 and cue.text.lower() == out[-1].text.lower():
            continue
        out.append(cue)
    return out


def finalize(cues: list[_Cue], opts: CueOptions) -> list[srt.Subtitle]:
    """Add linger/minimum duration without overlapping the next cue; build SRT entries."""
    cues = drop_junk(cues)
    subs: list[srt.Subtitle] = []
    for i, cue in enumerate(cues):
        end = max(cue.end + opts.linger, cue.start + opts.min_duration)
        if i + 1 < len(cues):
            end = min(end, cues[i + 1].start - opts.min_gap)
        end = max(end, cue.end)  # never cut off the spoken words
        subs.append(
            srt.Subtitle(
                index=len(subs) + 1,
                start=dt.timedelta(seconds=cue.start),
                end=dt.timedelta(seconds=end),
                content=wrap(cue.text, opts.line_chars),
            )
        )
    return subs
