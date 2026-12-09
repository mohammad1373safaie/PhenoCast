from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from phenostress.ui.main_window import MainWindow


def launch_desktop_app(
    argv: list[str] | None = None,
    workspace_dir: str | Path = "workspace",
    theme: str = "dark",
) -> int:
    """Launch the offline PhenoStress PySide6 desktop interface."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("PhenoStress")
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)

    window = MainWindow(workspace_dir=workspace_dir, initial_theme=theme)
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(launch_desktop_app())
