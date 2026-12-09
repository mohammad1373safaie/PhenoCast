"""Phase 15 TDD tests for PhenoCast SDT & FP/FN reduction analysis."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from phenostress.analysis.sdt_analysis import compute_sdt_fp_fn_analysis


def test_sdt_wide_format_fp_fn_reduction_and_chart(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 200
    y_true = rng.normal(3.0, 1.0, size=n)
    # Baseline with higher noise; hybrid gate with lower noise -> reduces both FP and FN
    pop_ridge = y_true + rng.normal(0.0, 0.95, size=n)
    hybrid_gate = y_true + rng.normal(0.0, 0.35, size=n)

    df = pd.DataFrame({
        "participant_id": [f"u{i % 10:02d}" for i in range(n)],
        "observed_target": y_true,
        "Population_Ridge": pop_ridge,
        "LSTM + Weighted Geometric Hybrid Gate": hybrid_gate,
    })
    csv_path = tmp_path / "test_predictions.csv"
    df.to_csv(csv_path, index=False)

    res = compute_sdt_fp_fn_analysis(
        csv_path,
        output_dir=tmp_path / "out",
        threshold_mode="absolute",
        threshold_value=3.5,
        criterion_shift=0.0,
        baseline_model="Population_Ridge",
    )
    s = res["summary_df"]
    assert res["baseline_model"] == "Population_Ridge"
    assert Path(res["csv_path"]).exists()
    assert Path(res["chart_path"]).exists()

    gate_row = s.loc[s["model"] == "LSTM + Weighted Geometric Hybrid Gate"].iloc[0]
    base_row = s.loc[s["model"] == "Population_Ridge"].iloc[0]
    assert gate_row["auc_roc"] > base_row["auc_roc"]
    assert gate_row["d_prime"] > base_row["d_prime"]
    assert gate_row["fp_reduction_pct"] > 0.0
    assert gate_row["fn_reduction_pct"] > 0.0
    assert base_row["fp_reduction_pct"] == 0.0
    assert base_row["fn_reduction_pct"] == 0.0


def test_sdt_long_format_and_personal_sd_mode(tmp_path: Path) -> None:
    rows = []
    rng = np.random.default_rng(7)
    for pid in range(6):
        y = rng.normal(2.5 + 0.3 * pid, 0.8, size=30)
        for day, yv in enumerate(y):
            rows.append({
                "participant_id": f"p{pid}",
                "origin_date": f"2025-01-{day+1:02d}",
                "split": "test",
                "model_id": "population_ridge",
                "observed_target": yv,
                "predicted_value": yv + rng.normal(0.0, 0.9),
            })
            rows.append({
                "participant_id": f"p{pid}",
                "origin_date": f"2025-01-{day+1:02d}",
                "split": "test",
                "model_id": "weighted_geometric_hybrid_gate",
                "observed_target": yv,
                "predicted_value": yv + rng.normal(0.0, 0.3),
            })
    csv_path = tmp_path / "predictions.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    res = compute_sdt_fp_fn_analysis(
        csv_path,
        output_dir=tmp_path / "out_long",
        threshold_mode="personal_sd",
        threshold_value=0.5,
    )
    s = res["summary_df"]
    assert set(s["model"]) == {"population_ridge", "weighted_geometric_hybrid_gate"}
    assert res["baseline_model"] == "population_ridge"
    assert Path(res["chart_path"]).exists()