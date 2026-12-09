"""Phase 18 Automated TDD Tests: Guided 5-Stage User Flow, Auto-Handoff & Session Restore."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_phase18_guided_stepper_autohandoff_and_session_restore(tmp_path: Path) -> None:
    """Verify 5-stage stepper navigation, cross-tab Auto-Handoff, and session state persistence."""
    ws_dir = tmp_path / "flow_ws"
    ws_dir.mkdir(parents=True, exist_ok=True)
    daily_csv = tmp_path / "sample_daily.csv"
    daily_csv.write_text("participant_id,date,stress\n001,2026-01-01,3.0\n", encoding="utf-8")

    run_dir = ws_dir / "phase8_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = run_dir / "test_predictions.csv"
    pred_csv.write_text("participant_id,date,y_true,Population_Ridge\n001,2026-01-02,3.5,3.2\n", encoding="utf-8")

    child_script = f"""
import os, sys
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
from phenostress.ui.main_window import MainWindow

app = QApplication.instance() or QApplication([])

win1 = MainWindow(workspace_dir=r"{ws_dir}")
assert win1.main_tabs.count() == 6
assert len(win1.workflow_stepper._buttons) == 5

# 1. Stepper navigation & bilingual update
win1.workflow_stepper.stage_clicked.emit(3)
assert win1.main_tabs.currentIndex() == 4
win1.toggle_language()
assert "SDT/ROC" in win1.workflow_stepper._buttons[3].text()

# 2. Daily CSV Auto-Handoff across Tabs 2, 3, 4
win1.sensor_row.set_path(r"{daily_csv}")
assert win1.kinematics_tab.csv_picker.path() == r"{daily_csv}"
assert win1.hybrid_benchmark_tab.csv_picker.path() == r"{daily_csv}"
assert win1.sequence_tab.csv_picker.path() == r"{daily_csv}"

# 3. Downstream Model -> Tab 5 (SDT) & Tab 6 (Report) Auto-Handoff
win1.hybrid_benchmark_tab.output_ready.emit(r"{run_dir}")
assert 2 in win1.workflow_stepper.completed_stages
assert win1.sdt_tab.pred_path_edit.text() == r"{pred_csv}"
assert win1.interpretation_tab.dir_edit.text() == r"{run_dir}"
win1.close()

# 4. Fresh launch restores full Session State (language, daily CSV, predictions CSV, output dir)
win2 = MainWindow(workspace_dir=r"{ws_dir}")
assert win2.current_language == "en"
assert win2.kinematics_tab.csv_picker.path() == r"{daily_csv}"
assert win2.sdt_tab.pred_path_edit.text() == r"{pred_csv}"
assert win2.interpretation_tab.dir_edit.text() == r"{run_dir}"
win2.close()
print("PHASE18_WORKFLOW_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", child_script],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "PHASE18_WORKFLOW_OK" in res.stdout