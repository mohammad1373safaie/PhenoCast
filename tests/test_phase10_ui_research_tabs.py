from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _write_mini_daily_csv(path: Path, n_participants: int = 6, n_days: int = 35) -> Path:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2026-01-01", periods=n_days, freq="D").strftime("%Y-%m-%d")
    rows = []
    for p in range(n_participants):
        pid = f"{p + 1:03d}"
        bias = (p - n_participants / 2.0) * 0.7
        for dt in dates:
            sleep_h = float(np.clip(7.0 + rng.normal(0, 0.9), 4.0, 10.0))
            night_u = float(max(0.0, 3.0 - 0.5 * (sleep_h - 7.0) + rng.normal(0, 0.8)))
            fpp_delay = 0.5 * np.log1p(night_u) + max(0.0, (8.0 - sleep_h) / 8.0)
            stress = float(np.clip(4.0 + bias + 0.5 * fpp_delay + rng.normal(0, 0.4), 0.0, 10.0))
            rows.append(
                {
                    "participant_id": pid,
                    "date": dt,
                    "stress": stress,
                    "quality_coverage": 0.85,
                    "feature_ema_pam": float(np.clip(8.0 - 0.5 * stress, 1.0, 10.0)),
                    "feature_sleep_hours": sleep_h,
                    "feature_night_unlock_num": night_u,
                    "feature_fpp_circadian_delay": fpp_delay,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_phase10_multitab_kinematics_hybrid_and_sequence_ui(tmp_path: Path) -> None:
    """
    Run the 6-tab PySide6 UI test in an isolated child process so importing PySide6
    never pollutes sys.modules for core headless tests.
    """
    csv_path = _write_mini_daily_csv(tmp_path / "mini_daily.csv")
    ws_dir = tmp_path / "ui_ws"

    child_script = f"""
import os, sys, time
from pathlib import Path

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
from phenostress.ui.main_window import MainWindow

qt_app = QApplication.instance() or QApplication([])

def _pump(worker_getter, timeout_sec=45.0):
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        w = worker_getter()
        if w is None or not w.isRunning():
            break
        qt_app.processEvents()
        time.sleep(0.02)
    w = worker_getter()
    if w is not None:
        w.wait(2000)
    for _ in range(5):
        qt_app.processEvents()

win = MainWindow(workspace_dir=Path(r"{ws_dir}"), initial_theme="dark")
try:
    win.show()
    qt_app.processEvents()
    assert win.main_tabs.count() == 6

    # Tab 2: Kinematics
    win.main_tabs.setCurrentIndex(1)
    win.kinematics_tab.csv_picker.set_path(r"{csv_path}")
    win.kinematics_tab.max_days_spin.setValue(35)
    win.kinematics_tab.start_kinematics()
    _pump(lambda: win.kinematics_tab._worker)
    assert win.kinematics_tab.summary_table.rowCount() >= 3
    assert len(win.kinematics_tab._plot_paths) == 3

    # Tab 3: Weighted Geometric Hybrid Gate & Ablation
    win.main_tabs.setCurrentIndex(2)
    win.hybrid_benchmark_tab.csv_picker.set_path(r"{csv_path}")
    win.hybrid_benchmark_tab.window_days_spin.setValue(0)
    win.hybrid_benchmark_tab.start_benchmark()
    _pump(lambda: win.hybrid_benchmark_tab._worker)
    assert win.hybrid_benchmark_tab.stage_table.rowCount() >= 4
    assert win.hybrid_benchmark_tab.ablation_table.rowCount() >= 8

    # Tab 4: Deep Sequence Models (LSTM & Transformer) if torch is installed
    try:
        import torch  # noqa: F401
        has_torch = True
    except Exception:
        has_torch = False

    if has_torch:
        win.main_tabs.setCurrentIndex(3)
        win.sequence_tab.csv_picker.set_path(r"{csv_path}")
        win.sequence_tab.window_days_spin.setValue(0)
        win.sequence_tab.max_epochs_spin.setValue(5)
        win.sequence_tab.start_sequence_benchmark()
        _pump(lambda: win.sequence_tab._worker)
        assert win.sequence_tab.metrics_table.rowCount() == 5

    # Tab 5: Research Interpretation & Chapter 4 Report
    win.main_tabs.setCurrentIndex(4)
    win.interpretation_tab.dir_edit.setText(str(Path(r"{ws_dir}")))
    win.interpretation_tab.generate_report()
    assert len(win.interpretation_tab.ch4_browser.toPlainText().strip()) > 20
finally:
    win.close()
    qt_app.processEvents()
"""

    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, "-c", child_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=90,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "PySide6" not in sys.modules