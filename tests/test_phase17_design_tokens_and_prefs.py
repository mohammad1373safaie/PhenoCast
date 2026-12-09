"""Phase 17 Automated TDD Tests: Design System Tokens & Persistent User Preferences."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_phase17_design_tokens_parity_and_qss_generation() -> None:
    from phenostress.ui.design_tokens import PALETTES, TYPOGRAPHY, build_app_stylesheet

    assert set(PALETTES["dark"].keys()) == set(PALETTES["light"].keys())
    assert set(TYPOGRAPHY.keys()) == {"fa", "en"}
    for theme in ("dark", "light"):
        for lang in ("fa", "en"):
            qss = build_app_stylesheet(theme, lang)
            assert PALETTES[theme]["bg"] in qss
            assert PALETTES[theme]["text"] in qss
            assert "min-width: 105px" in qss


def test_phase17_user_prefs_persistence_and_corruption_resilience(tmp_path: Path) -> None:
    from phenostress.ui.user_prefs import UserPrefs, load_user_prefs, prefs_file_path, save_user_prefs

    # Defaults on empty workspace
    default_p = load_user_prefs(tmp_path)
    assert default_p.theme == "dark"
    assert default_p.language == "fa"

    # Save & reload
    save_user_prefs(tmp_path, UserPrefs(theme="light", language="en"))
    reloaded = load_user_prefs(tmp_path)
    assert reloaded.theme == "light"
    assert reloaded.language == "en"

    # Corrupted JSON falls back cleanly without crashing
    prefs_file_path(tmp_path).write_text("{broken json", encoding="utf-8")
    fallback = load_user_prefs(tmp_path)
    assert fallback.theme == "dark"
    assert fallback.language == "fa"


def test_phase17_main_window_auto_restores_theme_and_language(tmp_path: Path) -> None:
    """Verify MainWindow saves theme/language toggles and restores them on next launch."""
    ws_dir = tmp_path / "prefs_ws"
    child_script = f"""
import os, sys
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from phenostress.ui.main_window import MainWindow

app = QApplication.instance() or QApplication([])

# First launch: defaults dark + fa, user toggles to light + en
win1 = MainWindow(workspace_dir=r"{ws_dir}")
assert win1._theme == "dark"
assert win1.current_language == "fa"
win1.toggle_theme()
win1.toggle_language()
assert win1._theme == "light"
assert win1.current_language == "en"
win1.close()

# Second launch: no explicit args -> restores light + en automatically
win2 = MainWindow(workspace_dir=r"{ws_dir}")
assert win2._theme == "light"
assert win2.current_language == "en"
assert win2.layoutDirection() == Qt.LayoutDirection.LeftToRight
assert win2.start_btn.text() == "Start Analysis"
win2.close()
print("PHASE17_PREFS_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", child_script],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "PHASE17_PREFS_OK" in res.stdout