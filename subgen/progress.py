"""Terminal progress display for the CLI."""

from __future__ import annotations

import shutil
import sys
import time
from typing import TextIO


def fmt_time(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    return f"{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class TerminalProgress:
    """Stage messages plus a single-line bar: percent, position, elapsed, ETA.

    On a terminal the bar redraws in place; when output is redirected to a
    file it prints a plain line every 5% instead.
    """

    def __init__(self, stream: TextIO = sys.stderr):
        self.stream = stream
        self.tty = stream.isatty()
        self.start = time.monotonic()
        self.stage_start = self.start
        self.transcribe_start: float | None = None
        self.last_pct_logged = -5.0
        self.bar_shown = False

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def stage(self, msg: str) -> None:
        if msg == "Transcribing":
            self.transcribe_start = time.monotonic()
        self._end_bar()
        self.stream.write(f"[{fmt_time(self.elapsed())}] {msg}...\n")
        self.stream.flush()

    def update(self, done: float, total: float, text: str) -> None:
        frac = min(done / total, 1.0) if total else 1.0
        pct = 100 * frac
        run = time.monotonic() - (self.transcribe_start or self.start)
        eta = run * (1 - frac) / frac if frac > 0.01 else None
        eta_s = fmt_time(eta) if eta is not None else "--:--:--"
        stats = (
            f"{pct:5.1f}%  {fmt_time(done)} / {fmt_time(total)}"
            f"  elapsed {fmt_time(self.elapsed())}  ETA {eta_s}"
        )

        if not self.tty:
            if pct - self.last_pct_logged >= 5 or frac >= 1.0:
                self.last_pct_logged = pct
                self.stream.write(stats + "\n")
                self.stream.flush()
            return

        width = shutil.get_terminal_size((100, 20)).columns - 1
        bar_w = max(10, min(40, width - len(stats) - 3))
        filled = int(bar_w * frac)
        bar = "█" * filled + "░" * (bar_w - filled)
        line = f"[{bar}] {stats}"
        room = width - len(line) - 2
        if room > 10 and text:
            line += "  " + (text if len(text) <= room else text[: room - 1] + "…")
        self.stream.write("\r" + line[:width].ljust(width))
        self.stream.flush()
        self.bar_shown = True

    def _end_bar(self) -> None:
        if self.bar_shown:
            self.stream.write("\n")
            self.bar_shown = False

    def finish(self) -> None:
        self._end_bar()
