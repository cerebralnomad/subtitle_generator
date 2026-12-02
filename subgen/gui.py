"""Qt (PySide6) desktop interface: pick a video, get an SRT.

All transcription goes through subgen.core, the same pipeline the CLI uses.
It runs in a worker thread so the window stays responsive.
"""

from __future__ import annotations

import sys
from importlib.resources import files
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QLocale, QLoggingCategory, QObject, QSettings, Qt, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .core import (
    AudioTrack,
    Cancelled,
    TranscribeOptions,
    TranscribeResult,
    audio_tracks,
    choose_track,
    default_output,
    languages,
    transcribe,
    write_srt,
)
from .models import DEFAULT_MODEL, MODEL_NOTES, ModelNotFoundError, available_models
from .progress import ProgressClock, fmt_time

APP_NAME = "Subtitle Generator"
VIDEO_FILTER = "Video files (*.mkv *.mp4 *.m4v *.mov *.avi *.webm *.ts);;All files (*)"
AUTO_LANGUAGE = "auto"

# Whisper codes QLocale doesn't know under the same name.
_LOCALE_ALIASES = {"jw": "jv", "haw": "haw_US", "yue": "yue_HK"}
_NAME_FALLBACKS = {"jw": "Javanese", "haw": "Hawaiian", "yue": "Cantonese", "la": "Latin"}


def language_label(code: str) -> str:
    """'German (Deutsch)' style label for a Whisper language code."""
    locale = QLocale(_LOCALE_ALIASES.get(code, code))
    if locale.language() == QLocale.Language.C:
        return _NAME_FALLBACKS.get(code, code)
    name = QLocale.languageToString(locale.language())
    native = locale.nativeLanguageName()
    # Skip the native name when it adds nothing ("English (American English)").
    if native and name.lower() not in native.lower():
        return f"{name} ({native})"
    return name


class TranscribeWorker(QObject):
    """Runs core.transcribe() and writes the SRT, reporting back via signals."""

    stage = Signal(str)
    progress = Signal(float, float, str, int)
    succeeded = Signal(object)  # TranscribeResult
    failed = Signal(str)
    cancelled = Signal()
    done = Signal()

    def __init__(self, video: Path, output: Path, options: TranscribeOptions):
        super().__init__()
        self.video = video
        self.output = output
        self.options = options
        self._cancel = False

    def cancel(self) -> None:
        # Plain attribute write: read from the worker thread between steps.
        self._cancel = True

    @Slot()
    def run(self) -> None:
        try:
            result = transcribe(
                self.video,
                self.options,
                progress=self.progress.emit,
                stage=self.stage.emit,
                cancel=lambda: self._cancel,
            )
            write_srt(result.subtitles, self.output)
        except Cancelled:
            self.cancelled.emit()
        except ModelNotFoundError as e:
            self.failed.emit(str(e))
        except Exception as e:  # decoding or model errors
            self.failed.emit(f"{type(e).__name__}: {e}")
        else:
            self.succeeded.emit(result)
        finally:
            self.done.emit()


class HelpWindow(QDialog):
    """The bundled help page (subgen/help.html), shown beside the main window."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} Help")
        browser = QTextBrowser(openExternalLinks=True)
        browser.setHtml(files("subgen").joinpath("help.html").read_text(encoding="utf-8"))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, rejected=self.close)
        layout = QVBoxLayout(self)
        layout.addWidget(browser)
        layout.addWidget(buttons)
        self.resize(640, 720)


class MainWindow(QMainWindow):
    def __init__(self, video: Optional[Path] = None):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.settings = QSettings()
        self.video: Optional[Path] = None
        self.tracks: list[AudioTrack] = []
        self.thread: Optional[QThread] = None
        self.worker: Optional[TranscribeWorker] = None
        self.clock: Optional[ProgressClock] = None
        self.close_when_done = False
        self.position: Optional[tuple[float, float]] = None
        self.count = 0  # subtitles so far in the current run
        self.confirmed_output: Optional[Path] = None  # overwrite already OK'd in the save dialog

        self.help_window: Optional[HelpWindow] = None
        self._build_ui()
        self._build_menus()
        self.tick = QTimer(self, interval=1000, timeout=self._update_elapsed)
        self._set_running(False)
        if video:
            self.set_video(video)
        self.resize(640, self.sizeHint().height())

    # ----- layout -----------------------------------------------------------

    def _build_ui(self) -> None:
        files = QGroupBox("Files")
        form = QFormLayout(files)

        self.video_edit = QLineEdit(placeholderText="Choose a video, or drop one on this window")
        self.video_edit.editingFinished.connect(self._video_typed)
        # A QLineEdit takes file drops itself and pastes in "file:///…" text,
        # so let drops on the text fields fall through to the window's handler.
        self.video_edit.setAcceptDrops(False)
        browse = QPushButton("Browse…", clicked=self.browse_video)
        form.addRow("Video:", self._row(self.video_edit, browse))

        self.output_edit = QLineEdit(placeholderText="Saved next to the video")
        self.output_edit.setAcceptDrops(False)
        save_as = QPushButton("Save as…", clicked=self.browse_output)
        form.addRow("Subtitles:", self._row(self.output_edit, save_as))

        opts = QGroupBox("Options")
        form = QFormLayout(opts)

        self.model_combo = QComboBox()
        installed = available_models()
        names = list(MODEL_NOTES) + [m for m in installed if m not in MODEL_NOTES]
        for name in names:
            label = {"turbo": "turbo (slower, most accurate)", "small": "small (faster)"}.get(name, name)
            if name not in installed:
                label += " (not installed)"
            self.model_combo.addItem(label, name)
            if name not in installed:
                self.model_combo.model().item(self.model_combo.count() - 1).setEnabled(False)
        saved = self.settings.value("model", DEFAULT_MODEL)
        self._select_data(self.model_combo, saved if saved in installed else DEFAULT_MODEL)
        self.model_note = QLabel(wordWrap=True)
        self.model_note.setStyleSheet("color: palette(placeholder-text);")
        self.model_combo.currentIndexChanged.connect(self._update_model_note)
        form.addRow("Model:", self.model_combo)
        form.addRow("", self.model_note)
        self._update_model_note()

        self.language_combo = QComboBox()
        self.language_combo.addItem("Detect automatically", AUTO_LANGUAGE)
        for code in sorted(languages(), key=language_label):
            self.language_combo.addItem(language_label(code), code)
        self._select_data(self.language_combo, self.settings.value("language", "en"))
        self.language_combo.currentIndexChanged.connect(self._language_changed)
        form.addRow("Spoken language:", self.language_combo)

        self.translate_check = QCheckBox("Translate the speech into English subtitles")
        form.addRow("", self.translate_check)

        self.track_combo = QComboBox()
        self.track_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        form.addRow("Audio track:", self.track_combo)
        self._language_changed()

        # Progress
        self.stage_label = QLabel("Ready.")
        self.bar = QProgressBar(maximum=1000, textVisible=True)
        self.bar.setFormat("%p%")
        self.stats_label = QLabel()
        self.text_label = QLabel()
        self.text_label.setStyleSheet("color: palette(placeholder-text); font-style: italic;")
        self.text_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.result_label = QLabel(wordWrap=True, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)

        self.start_button = QPushButton("Generate subtitles", clicked=self.start)
        self.start_button.setDefault(True)
        self.cancel_button = QPushButton("Cancel", clicked=self.cancel)
        self.folder_button = QPushButton("Show in folder", clicked=self.show_folder)
        self.folder_button.hide()
        buttons = QHBoxLayout()
        buttons.addWidget(self.folder_button)
        buttons.addStretch()
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.start_button)

        root = QVBoxLayout()
        root.addWidget(files)
        root.addWidget(opts)
        root.addWidget(self.stage_label)
        root.addWidget(self.bar)
        root.addWidget(self.stats_label)
        root.addWidget(self.text_label)
        root.addWidget(self.result_label)
        root.addStretch()
        root.addLayout(buttons)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self.open_action = QAction("&Open Video…", self, shortcut=QKeySequence.StandardKey.Open,
                                   triggered=self.browse_video)
        file_menu.addAction(self.open_action)
        file_menu.addSeparator()
        file_menu.addAction(QAction("&Quit", self, shortcut=QKeySequence("Ctrl+Q"),
                                    triggered=self.close))

        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction(QAction(f"{APP_NAME} &Help", self, shortcut=QKeySequence.StandardKey.HelpContents,
                                    triggered=self.show_help))
        help_menu.addSeparator()
        help_menu.addAction(QAction(f"&About {APP_NAME}", self, triggered=self.show_about))

    def show_help(self) -> None:
        if self.help_window is None:
            self.help_window = HelpWindow(self)
        self.help_window.show()
        self.help_window.raise_()
        self.help_window.activateWindow()

    def show_about(self) -> None:
        QMessageBox.about(
            self, f"About {APP_NAME}",
            f"<h3>{APP_NAME} {__version__}</h3>"
            "<p>Generates SRT subtitles from video files. Speech recognition runs "
            "entirely on this computer with OpenAI's Whisper models (via faster-whisper); "
            "nothing is uploaded and no internet connection is needed.</p>"
            "<p>Licensed under the GNU General Public License v3 or later.</p>",
        )

    @staticmethod
    def _row(*widgets: QWidget) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        for x in widgets:
            lay.addWidget(x)
        return w

    @staticmethod
    def _select_data(combo: QComboBox, data) -> None:
        i = combo.findData(data)
        if i >= 0:
            combo.setCurrentIndex(i)

    # ----- choices ----------------------------------------------------------

    def _model(self) -> str:
        return self.model_combo.currentData()

    def _language(self) -> Optional[str]:
        code = self.language_combo.currentData()
        return None if code == AUTO_LANGUAGE else code

    def _update_model_note(self) -> None:
        note = MODEL_NOTES.get(self._model(), "")
        self.model_note.setText(note)
        self.model_note.setVisible(bool(note))

    def _language_changed(self) -> None:
        self.translate_check.setEnabled(self._language() != "en")
        if not self.translate_check.isEnabled():
            self.translate_check.setChecked(False)
        self._fill_tracks()

    def _fill_tracks(self) -> None:
        keep = self.track_combo.currentData()
        self.track_combo.clear()
        if not self.tracks:
            self.track_combo.addItem("Automatic (choose a video first)", None)
            return
        auto = choose_track(self.tracks, self._language())
        self.track_combo.addItem(f"Automatic: {self._track_text(auto)}", None)
        for t in self.tracks:
            self.track_combo.addItem(self._track_text(t), t.index)
        self._select_data(self.track_combo, keep)

    @staticmethod
    def _track_text(t: AudioTrack) -> str:
        lang = language_label(t.language) if t.language else "unknown language"
        text = f"Track {t.index + 1}: {lang}, {t.channels} ch, {t.codec}"
        return f"{text}, {t.title}" if t.title else text

    def set_video(self, path: Path) -> None:
        path = path.expanduser()
        self.video = path
        self.video_edit.setText(str(path))
        self.tracks = []
        if path.is_file():
            try:
                self.tracks = audio_tracks(path)
            except Exception as e:
                QMessageBox.warning(self, APP_NAME, f"Couldn't read {path.name}:\n{e}")
            else:
                if not self.tracks:
                    QMessageBox.warning(self, APP_NAME, f"{path.name} has no audio tracks.")
            self.settings.setValue("last_dir", str(path.parent))
            self.output_edit.setText(str(default_output(path)))
        self._fill_tracks()
        self._clear_result()

    def _video_typed(self) -> None:
        # editingFinished also fires on focus loss; only react to a real change.
        text = self.video_edit.text().strip()
        if text.startswith("file:"):  # a pasted file URL
            text = QUrl(text).toLocalFile()
        if text and Path(text).expanduser() != self.video:
            self.set_video(Path(text))

    def browse_video(self) -> None:
        start = self.settings.value("last_dir", str(Path.home()))
        name, _ = QFileDialog.getOpenFileName(self, "Choose a video", start, VIDEO_FILTER)
        if name:
            self.set_video(Path(name))

    def browse_output(self) -> None:
        start = self.output_edit.text() or self.settings.value("last_dir", str(Path.home()))
        # The dialog asks before overwriting, so start() needn't ask again.
        name, _ = QFileDialog.getSaveFileName(self, "Save subtitles as", start, "SubRip subtitles (*.srt)")
        if name:
            if not name.lower().endswith(".srt"):
                name += ".srt"
            self.output_edit.setText(name)
            self.confirmed_output = Path(name)

    def dragEnterEvent(self, event) -> None:
        if not self._running() and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = [u for u in event.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.set_video(Path(urls[0].toLocalFile()))

    # ----- running ----------------------------------------------------------

    def _running(self) -> bool:
        return self.thread is not None

    def _set_running(self, running: bool) -> None:
        for w in self.centralWidget().findChildren(QGroupBox):
            w.setEnabled(not running)
        self.start_button.setEnabled(not running)
        self.open_action.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.cancel_button.setVisible(running)
        self.bar.setVisible(running)
        self.stats_label.setVisible(running)
        self.text_label.setVisible(running)

    def _clear_result(self) -> None:
        self.result_label.clear()
        self.folder_button.hide()
        self.stage_label.setText("Ready.")

    def start(self) -> None:
        video = Path(self.video_edit.text()).expanduser()
        if not self.video_edit.text() or not video.is_file():
            QMessageBox.warning(self, APP_NAME, "Choose a video file first.")
            return
        output = Path(self.output_edit.text()).expanduser() if self.output_edit.text() else default_output(video)
        if output.exists() and output != self.confirmed_output:
            answer = QMessageBox.question(
                self, APP_NAME, f"{output.name} already exists. Replace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        language = self._language()
        options = TranscribeOptions(
            model=self._model(),
            language=language,
            task="translate" if self.translate_check.isChecked() else "transcribe",
            audio_track=self.track_combo.currentData(),
        )
        self.settings.setValue("model", options.model)
        self.settings.setValue("language", language or AUTO_LANGUAGE)

        self._clear_result()
        self.output = output
        self.options = options
        self.clock = ProgressClock()
        self.count = 0
        self.video_name = video.name
        self.setWindowTitle(f"Generating subtitles for {self.video_name}")
        self.bar.setValue(0)
        self.bar.setRange(0, 0)  # busy indicator until transcription starts
        self.stats_label.clear()
        self.text_label.clear()

        self.thread = QThread(self)
        self.worker = TranscribeWorker(video, output, options)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.stage.connect(self.on_stage)
        self.worker.progress.connect(self.on_progress)
        self.worker.succeeded.connect(self.on_succeeded)
        self.worker.failed.connect(self.on_failed)
        self.worker.cancelled.connect(self.on_cancelled)
        self.worker.done.connect(self.thread.quit)
        self.thread.finished.connect(self.on_thread_finished)

        self._set_running(True)
        self._update_elapsed()
        self.tick.start()
        self.thread.start()

    def cancel(self) -> None:
        if self.worker:
            self.worker.cancel()
            self.cancel_button.setEnabled(False)
            self.stage_label.setText("Stopping…")

    @Slot(str)
    def on_stage(self, msg: str) -> None:
        self.clock.stage(msg)
        if self.worker and self.worker._cancel:
            return
        if msg.startswith("Decoding audio"):
            msg = "Decoding audio"  # core numbers tracks from 0; the window shows Track 1, 2…
        self.stage_label.setText(msg + "…")
        if msg == "Transcribing":
            self.bar.setRange(0, 1000)

    @Slot(float, float, str, int)
    def on_progress(self, done: float, total: float, text: str, count: int) -> None:
        frac = min(done / total, 1.0) if total else 1.0
        self.bar.setRange(0, 1000)
        self.bar.setValue(int(frac * 1000))
        self.position = (done, total)
        self.count = count
        self.setWindowTitle(f"{frac:.0%} · Generating subtitles for {self.video_name}")
        self._update_elapsed()
        if text:
            self.text_label.setText(
                self.text_label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, self.text_label.width())
            )

    def _update_elapsed(self) -> None:
        if not self.clock:
            return
        parts = [f"Elapsed {fmt_time(self.clock.elapsed())}"]
        if self.bar.maximum() and self.position:
            done, total = self.position
            frac = min(done / total, 1.0) if total else 1.0
            eta = self.clock.eta(frac)
            parts.insert(0, f"{fmt_time(done)} / {fmt_time(total)} of audio")
            parts.insert(0, f"{self.count:,} subtitle{'' if self.count == 1 else 's'} so far")
            parts.append(f"ETA {fmt_time(eta)}" if eta is not None else "ETA estimating…")
        self.stats_label.setText("    ".join(parts))

    @Slot(object)
    def on_succeeded(self, result: TranscribeResult) -> None:
        elapsed = self.clock.elapsed()
        speed = result.duration / elapsed if elapsed else 0
        language = language_label(result.language)
        if self.options.language is None:
            language += f" (detected, {result.language_probability:.0%} sure)"
        self.stage_label.setText(f"Done in {fmt_time(elapsed)}.")
        self.result_label.setText(
            f"Wrote {len(result.subtitles):,} subtitles to {self.output}\n"
            f"Audio track: {self._track_text(result.track)}\n"
            f"Language: {language}\n"
            f"Audio length: {fmt_time(result.duration)}\n"
            f"Total time: {fmt_time(elapsed)} ({speed:.1f}x real time)"
        )
        self.folder_button.show()

    @Slot(str)
    def on_failed(self, message: str) -> None:
        self.stage_label.setText("Failed.")
        self.result_label.setText(message)
        if not self.close_when_done:
            QMessageBox.critical(self, APP_NAME, message)

    @Slot()
    def on_cancelled(self) -> None:
        self.stage_label.setText(f"Cancelled after {fmt_time(self.clock.elapsed())}.")

    @Slot()
    def on_thread_finished(self) -> None:
        self.tick.stop()
        self.thread.deleteLater()
        self.worker.deleteLater()
        self.thread = self.worker = None
        self.position = None
        self.setWindowTitle(APP_NAME)
        self._set_running(False)
        if self.close_when_done:
            self.close()

    def show_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output.parent)))

    def closeEvent(self, event) -> None:
        if not self._running():
            event.accept()
            return
        answer = QMessageBox.question(
            self, APP_NAME, "Subtitles are still being generated. Stop and quit?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            # The worker stops at its next check (a few seconds at most);
            # on_thread_finished closes the window then.
            self.close_when_done = True
            self.cancel()
        event.ignore()


def main(argv: Optional[list[str]] = None) -> int:
    argv = sys.argv if argv is None else argv
    # Native-script language names make Qt log "OpenType support missing for
    # <font>, script N" (info level) for fonts without those tables. The text still
    # renders, so hide them. QT_LOGGING_RULES still overrides this.
    QLoggingCategory.setFilterRules("qt.text.font.db.info=false")
    app = QApplication(argv)
    app.setApplicationName("subgen")
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName("subgen")
    app.setApplicationVersion(__version__)
    args = [a for a in app.arguments()[1:] if not a.startswith("-")]
    window = MainWindow(Path(args[0]) if args else None)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
