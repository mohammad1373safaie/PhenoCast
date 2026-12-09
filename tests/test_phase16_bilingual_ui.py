"""Phase 16 Automated TDD Tests: Live Bilingual (FA RTL <-> EN LTR) UI Switching."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_phase16_i18n_key_parity_and_no_v2() -> None:
    from phenostress.ui.i18n import TRANSLATIONS, tr

    fa_keys = set(TRANSLATIONS["fa"].keys())
    en_keys = set(TRANSLATIONS["en"].keys())
    assert fa_keys == en_keys, f"Key mismatch: {fa_keys ^ en_keys}"
    for lang, table in TRANSLATIONS.items():
        for k, val in table.items():
            assert "v2" not in val.lower(), f"Forbidden 'v2' in {lang}:{k} -> {val}"
    assert "PhenoCast" in tr("en", "window_title", version="1.0.0")
    assert "PhenoCast" in tr("fa", "window_title", version="1.0.0")


def test_phase16_live_bilingual_toggle_across_all_6_tabs(tmp_path: Path) -> None:
    """Verify live FA (RTL) -> EN (LTR) -> FA (RTL) switching in an isolated Qt process."""
    ws_dir = tmp_path / "bilingual_ws"
    child_script = f"""
import os, sys
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from phenostress.ui.main_window import MainWindow

app = QApplication.instance() or QApplication([])
win = MainWindow(workspace_dir=r"{ws_dir}", initial_language="fa")
assert win.current_language == "fa"
assert win.layoutDirection() == Qt.LayoutDirection.RightToLeft
assert win.main_tabs.count() == 6
assert "English" in win.lang_toggle_btn.text()

# Toggle to English (LTR)
win.toggle_language()
assert win.current_language == "en"
assert win.layoutDirection() == Qt.LayoutDirection.LeftToRight
assert "Forecasting" in win.windowTitle()
assert win.main_tabs.tabText(0).startswith("1. Core Experiment")
assert win.main_tabs.tabText(4).startswith("5. Signal Detection")
assert win.start_btn.text() == "Start Analysis"
assert "فارسی" in win.lang_toggle_btn.text()

# Toggle back to Persian (RTL)
win.toggle_language()
assert win.current_language == "fa"
assert win.layoutDirection() == Qt.LayoutDirection.RightToLeft
assert win.start_btn.text() == "شروع تحلیل"
win.close()
print("PHASE16_BILINGUAL_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", child_script],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "PHASE16_BILINGUAL_OK" in res.stdout