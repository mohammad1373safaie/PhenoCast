"""Phase 19 Automated TDD Tests: Tableau-Grade 100% Offline Interactive Dashboard."""
from __future__ import annotations

from pathlib import Path
import pandas as pd


def test_phase19_build_offline_interactive_dashboard_all_panels(tmp_path: Path) -> None:
    from phenostress.reporting.interactive_dashboard import build_interactive_dashboard

    pd.DataFrame(
        [
            {"model": "LSTM + Weighted_Geometric_Gate", "participant_macro_mae": 0.7073, "n_participants": 209},
            {"model": "Population_Ridge", "participant_macro_mae": 0.7783, "n_participants": 209},
        ]
    ).to_csv(tmp_path / "test_metrics.csv", index=False)

    pd.DataFrame(
        [
            {"model": "Ridge + Gate", "cold_start_bin": "0d (Cold-Start)", "delta_mae_mean": 0.0, "break_even_bin": "8-14d (Wk 2)"},
            {"model": "Ridge + Gate", "cold_start_bin": "8-14d (Wk 2)", "delta_mae_mean": -0.014, "break_even_bin": "8-14d (Wk 2)"},
        ]
    ).to_csv(tmp_path / "personalization_break_even.csv", index=False)

    pd.DataFrame(
        [
            {"feature": "personal_delta", "mean_abs_shap": 0.1402},
            {"feature": "feature_fpp_night_phone_ratio", "mean_abs_shap": 0.3648},
        ]
    ).to_csv(tmp_path / "feature_importance.csv", index=False)

    pd.DataFrame(
        [
            {"model": "Population_Ridge", "fp": 183, "fn": 45, "roc_auc": 0.732},
            {"model": "LSTM + Gate", "fp": 148, "fn": 41, "roc_auc": 0.780},
        ]
    ).to_csv(tmp_path / "sdt_fp_fn_summary.csv", index=False)

    pd.DataFrame(
        [
            {"participant_id": "S01", "date": "2026-01-01", "y_true": 3.0, "Population_Ridge": 2.7, "LSTM_Gate": 2.9},
            {"participant_id": "S01", "date": "2026-01-02", "y_true": 4.0, "Population_Ridge": 3.1, "LSTM_Gate": 3.8},
        ]
    ).to_csv(tmp_path / "test_predictions.csv", index=False)

    html_path = build_interactive_dashboard(tmp_path)
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")
    assert "100% Offline" in content
    assert "studentSelect" in content
    assert "S01" in content
    assert "0.7073" in content
    # Must NOT depend on any external CDN URL
    assert '<script src="https://cdn.plot.ly' not in content and "Plotly.newPlot" in content