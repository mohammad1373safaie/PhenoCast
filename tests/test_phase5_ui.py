from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest


def test_core_decoupled_from_pyside6_in_clean_process() -> None:
    """Verify importing phenostress core & ExperimentService never loads PySide6 (headless server safe)."""
    code = (
        "import sys; "
        "import phenostress; "
        "from phenostress.services.experiment_service import ExperimentService; "
        "assert 'PySide6' not in sys.modules, 'Core leaked PySide6 into sys.modules!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_UI02_main_window_loads_cleanly_and_executes_threaded_analysis(
    tmp_path: Path,
) -> None:
    """
    UI02 + UI01 + UI03:
      - Imports PySide6 and phenostress.ui strictly INSIDE this test function so pytest
        collection never leaks PySide6 into sys.modules before core tests execute.
      - Verifies MainWindow initializes cleanly in Persian RTL with all 3 panels,
        Drag & Drop inputs, theme switching, and disabled future-module button.
      - Runs a real threaded synthetic analysis via ExperimentWorker (QThread) without
        freezing the Qt event loop, streaming live logs and real test metrics.
      - Verifies UI01 stale banner triggers immediately when settings/inputs change after a run.
      - Verifies UI03 worker error handling reports clear Persian message without crashing UI.
    """
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from phenostress.ui.main_window import MainWindow

    qt_app = QApplication.instance()
    if qt_app is None:
        qt_app = QApplication([])

    def _pump_until_worker_done(win: MainWindow, timeout_sec: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while win._worker is not None and win._worker.isRunning() and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.02)
        if win._worker is not None:
            win._worker.wait(2000)
        for _ in range(5):
            qt_app.processEvents()

    window = MainWindow(workspace_dir=tmp_path / "ui_workspace", initial_theme="dark")
    try:
        window.show()
        qt_app.processEvents()

        # 1. Verify RTL layout & core UI sections
        assert window.layoutDirection() == Qt.LayoutDirection.RightToLeft
        assert window.sensor_row.path_edit.acceptDrops() is True
        assert window.ema_row.path_edit.acceptDrops() is True
        assert window.dictionary_row.path_edit.acceptDrops() is True
        assert window.start_btn.text() == "شروع تحلیل"
        assert window.future_module_btn.isEnabled() is False
        assert "در دست توسعه" in window.future_module_btn.text()
        assert "مصنوعی" in window.mode_banner.text()

        # 2. Verify Dark <-> Light theme switching
        window.toggle_theme()
        assert window.property("theme") == "light"
        window.toggle_theme()
        assert window.property("theme") == "dark"

        # 3. Verify non-blocking QThread execution on synthetic demo (UI02)
        window.synthetic_radio.setChecked(True)
        window.base_model_combo.setCurrentIndex(1)  # hybrid_plus_ridge
        window.shap_checkbox.setChecked(True)
        window.start_analysis()

        assert window._worker is not None
        assert window.start_btn.isEnabled() is False

        _pump_until_worker_done(window, timeout_sec=30.0)

        assert window.start_btn.isEnabled() is True
        assert window.results_table.rowCount() == 3
        assert "با موفقیت پایان یافت" in window.log_box.toPlainText()
        assert window._last_manifest is not None
        assert "shap_values.parquet" in window._last_manifest.artifacts

        # 4. Verify UI01: changing any setting immediately flags displayed results as stale
        assert window.stale_banner.isVisible() is False
        window.seed_spin.setValue(99)
        qt_app.processEvents()
        assert window.stale_banner.isVisible() is True

        # 5. Verify UI03: invalid real file path triggers graceful worker error without crashing
        window.real_files_radio.setChecked(True)
        window.sensor_row.set_path(str(tmp_path / "does_not_exist.csv"))
        window.start_analysis()

        _pump_until_worker_done(window, timeout_sec=15.0)

        assert window.start_btn.isEnabled() is True
        assert "یافت نشد" in window.log_box.toPlainText()
    finally:
        window.close()
        qt_app.processEvents()
