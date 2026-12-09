"""
PhenoCast Official Desktop Launcher (with Full-Screen Intro Splash Video).
Place this file in D:\PhenoCast\run_phenocast.py and run:
    .venv\Scripts\python.exe run_phenocast.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PySide6.QtWidgets import QApplication
from phenostress.ui.main_window import MainWindow
from phenostress.ui.splash_screen import launch_with_splash


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("PhenoCast")

    video_path = ROOT_DIR / "assets" / "phenocast_intro.mp4"
    workspace_dir = ROOT_DIR / "workspace"

    _splash = launch_with_splash(
        window_factory=lambda: MainWindow(workspace_dir=workspace_dir),
        video_path=video_path,
    )
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())