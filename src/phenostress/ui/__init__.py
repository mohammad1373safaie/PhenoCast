from __future__ import annotations

from typing import Any

__all__ = ["MainWindow", "launch_desktop_app"]


def __getattr__(name: str) -> Any:
    if name == "MainWindow":
        from phenostress.ui.main_window import MainWindow

        return MainWindow
    if name == "launch_desktop_app":
        from phenostress.ui.app import launch_desktop_app

        return launch_desktop_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
