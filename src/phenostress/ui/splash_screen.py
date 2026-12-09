"""
Full-Screen Video Splash Screen for PhenoCast Desktop Application.
Plays an intro logo video (e.g., assets/phenocast_intro.mp4) in full-screen mode
on startup and transitions smoothly into MainWindow when finished (or on click / Esc).
Includes an automatic fallback splash card if QtMultimedia or the video file is unavailable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QFont, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class VideoSplashScreen(QWidget):
    """Frameless full-screen video splash screen with safe fallback and click/Esc skip."""

    def __init__(
        self,
        video_path: str | Path,
        on_finished: Callable[[], None],
        max_duration_ms: int = 9000,
        fallback_duration_ms: int = 2400,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._video_path = Path(video_path)
        self._on_finished = on_finished
        self._completed = False
        self._player = None
        self._audio = None

        self.setWindowFlags(
            Qt.WindowType.SplashScreen
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setStyleSheet("background-color: #0F172A; color: #F8FAFC;")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._fallback_timer = QTimer(self)
        self._fallback_timer.setSingleShot(True)
        self._fallback_timer.timeout.connect(self._finish)

        if self._video_path.exists() and self._try_setup_video(layout):
            self._fallback_timer.start(max_duration_ms)
        else:
            self._setup_fallback_card(layout)
            self._fallback_timer.start(fallback_duration_ms)

    def _try_setup_video(self, layout: QVBoxLayout) -> bool:
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            from PySide6.QtMultimediaWidgets import QVideoWidget
        except Exception:
            return False

        video_widget = QVideoWidget(self)
        video_widget.setStyleSheet("background-color: #0F172A;")
        layout.addWidget(video_widget, stretch=1)

        hint = QLabel("PhenoCast — Press Esc or Click to Enter  |  برای ورود کلیک کنید یا Esc بزنید", self)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet(
            "background-color: #0F172A; color: #94A3B8; font-size: 10pt; padding: 8px;"
        )
        layout.addWidget(hint)

        player = QMediaPlayer(self)
        audio = QAudioOutput(self)
        audio.setVolume(0.5)
        player.setAudioOutput(audio)
        player.setVideoOutput(video_widget)
        player.setSource(QUrl.fromLocalFile(str(self._video_path.resolve())))

        def _on_media_status(status) -> None:
            if status in (
                QMediaPlayer.MediaStatus.EndOfMedia,
                QMediaPlayer.MediaStatus.InvalidMedia,
            ):
                self._finish()

        def _on_error(*_args) -> None:
            self._finish()

        player.mediaStatusChanged.connect(_on_media_status)
        player.errorOccurred.connect(_on_error)
        self._player = player
        self._audio = audio
        player.play()
        return True

    def _setup_fallback_card(self, layout: QVBoxLayout) -> None:
        title = QLabel("PhenoCast", self)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setFont(QFont("Segoe UI", 48, QFont.Weight.Bold))
        title.setStyleSheet("color: #38BDF8; letter-spacing: 2px;")

        sub = QLabel(
            "Digital Phenotyping & Academic Stress Forecasting\n"
            "پلتفرم فنوتیپ‌یابی دیجیتال و پیش‌بینی استرس تحصیلی",
            self,
        )
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet("color: #CBD5E1; font-size: 14pt; padding-top: 12px;")

        layout.addStretch(1)
        layout.addWidget(title)
        layout.addWidget(sub)
        layout.addStretch(1)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Space, Qt.Key.Key_Return):
            self._finish()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._finish()
        super().mousePressEvent(event)

    def _finish(self) -> None:
        if self._completed:
            return
        self._completed = True
        self._fallback_timer.stop()
        if self._player is not None:
            try:
                self._player.stop()
            except Exception:
                pass
        self.close()
        self._on_finished()


def launch_with_splash(
    window_factory: Callable[[], QWidget],
    video_path: str | Path = "assets/phenocast_intro.mp4",
) -> VideoSplashScreen:
    """Display the full-screen splash video, then instantiate and show MainWindow."""
    holder: dict[str, QWidget] = {}

    def _open_main() -> None:
        win = window_factory()
        holder["win"] = win
        win.show()

    splash = VideoSplashScreen(video_path=video_path, on_finished=_open_main)
    splash._main_holder = holder  # keep reference alive
    splash.showFullScreen()
    return splash