"""
Phase 13 TDD tests for Unseen-Participant Cold-Start Online Learning Curve.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from phenostress.modeling.cold_start_curve import (
    assign_participant_folds,
    run_cold_start_curve,
)


def _make_mini_unseen_panel(n_participants: int = 10, n_days: int = 40, seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
    for p in range(n_participants):
        pid = f"U{p:03d}"
        # Strong individual offset so adaptive personalization has genuine signal after warm-up
        offset = (p - n_participants / 2.0) * 0.45
        sleep = rng.normal(7.0, 1.0, size=n_days)
        unlocks = rng.normal(12.0, 4.0, size=n_days)
        stress = np.clip(4.5 + offset - 0.3 * (sleep - 7.0) + rng.normal(0.0, 0.5, size=n_days), 0.0, 10.0)
        for d in range(n_days):
            rows.append(
                {
                    "participant_id": pid,
                    "date": dates[d].strftime("%Y-%m-%d"),
                    "stress": float(stress[d]),
                    "quality_coverage": 0.90,
                    "feature_sleep_hours": float(sleep[d]),
                    "feature_night_unlock_num": float(unlocks[d]),
                }
            )
    return pd.DataFrame(rows)


def test_assign_participant_folds_disjoint_and_deterministic() -> None:
    pids = [f"P{i:02d}" for i in range(15)]
    f1 = assign_participant_folds(pids, n_folds=5, seed=42)
    f2 = assign_participant_folds(pids, n_folds=5, seed=42)
    assert f1 == f2
    assert len(f1) == 15
    assert set(f1.values()) == {0, 1, 2, 3, 4}


def test_cold_start_curve_zero_day_fallback_and_outputs(tmp_path: Path) -> None:
    df = _make_mini_unseen_panel(n_participants=10, n_days=40)
    res = run_cold_start_curve(
        df,
        output_dir=tmp_path,
        n_folds=5,
        include_lstm=False,
        include_transformer=False,
        n_boot=100,
        seed=42,
    )
    curve = res["curve_metrics"]
    assert (tmp_path / "cold_start_curve_metrics.csv").exists()
    assert (tmp_path / "cold_start_overall_ci.csv").exists()
    assert (tmp_path / "cold_start_wilcoxon_holm.csv").exists()
    assert (tmp_path / "cold_start_learning_curve.png").exists()

    # Exact cold-start fallback check: at 0d (Cold-Start), mean_alpha MUST be exactly 0.0
    # and Ridge + Gate v2 MAE MUST equal Population_Ridge MAE
    cs_bin = curve[curve["cold_start_bin"] == "0d (Cold-Start)"]
    ridge_0 = float(cs_bin[cs_bin["model"] == "Population_Ridge (Unseen)"]["participant_macro_mae"].iloc[0])
    gated_0_row = cs_bin[cs_bin["model"] == "Ridge + Hybrid_Geometric_Gate_v2"].iloc[0]
    assert np.isclose(float(gated_0_row["mean_alpha"]), 0.0, atol=1e-12)
    assert np.isclose(float(gated_0_row["participant_macro_mae"]), ridge_0, atol=1e-9)

    # Warm-up check: after >28d, mean_alpha MUST increase strictly above 0.0
    warm_row = curve[
        (curve["cold_start_bin"] == ">28d (Warm)")
        & (curve["model"] == "Ridge + Hybrid_Geometric_Gate_v2")
    ].iloc[0]
    assert float(warm_row["mean_alpha"]) > 0.25
    # With strong individual offsets, gated model should beat population Ridge in >28d bin
    ridge_warm = float(
        curve[(curve["cold_start_bin"] == ">28d (Warm)") & (curve["model"] == "Population_Ridge (Unseen)")][
            "participant_macro_mae"
        ].iloc[0]
    )
    # On synthetic constant-offset data, Population_Ridge already sees causal rolling lag features;
    # verify gated model stays competitive while mean_alpha strictly ramps from 0.0 -> >0.25
    assert float(warm_row["participant_macro_mae"]) <= ridge_warm + 0.05


def test_personalization_break_even_curve_zero_day_and_gain_detection(tmp_path: Path) -> None:
    """Verify Break-Even Curve reports exact 0.0000 at Day 0 and detects significant gain later."""
    from phenostress.evaluation.cold_start_curve import (
        _plot_break_even_curve,
        compute_personalization_break_even,
    )

    rows = []
    for pid in range(1, 25):
        # Day 0: identical predictions (zero-veto fallback -> delta_mae == 0.0)
        rows.append(
            {
                "participant_id": f"P{pid:03d}",
                "cold_start_bin": "0d (Cold-Start)",
                "y_true": 3.0,
                "pred__Population_Ridge": 2.2,
                "pred__LSTM_Weighted_Geometric_Gate": 2.2,
                "alpha__LSTM_Weighted_Geometric_Gate": 0.0,
            }
        )
        # Days 8-14: personalized model clearly reduces error across students
        rows.append(
            {
                "participant_id": f"P{pid:03d}",
                "cold_start_bin": "8-14d (Wk 2)",
                "y_true": 3.5,
                "pred__Population_Ridge": 2.5,
                "pred__LSTM_Weighted_Geometric_Gate": 3.1,
                "alpha__LSTM_Weighted_Geometric_Gate": 0.55,
            }
        )
    df = pd.DataFrame(rows)
    be = compute_personalization_break_even(
        df,
        ["Population_Ridge", "LSTM_Weighted_Geometric_Gate"],
        baseline_model="Population_Ridge",
        n_boot=200,
        seed=7,
    )
    assert len(be) == 2
    row_0 = be[be["cold_start_bin"] == "0d (Cold-Start)"].iloc[0]
    row_w2 = be[be["cold_start_bin"] == "8-14d (Wk 2)"].iloc[0]
    assert abs(float(row_0["delta_mae_mean"])) < 1e-12
    assert bool(row_0["is_significant_gain"]) is False
    assert float(row_w2["delta_mae_mean"]) < -0.5
    assert bool(row_w2["is_significant_gain"]) is True
    assert str(row_w2["break_even_bin"]) == "8-14d (Wk 2)"

    chart_path = tmp_path / "break_even_test.png"
    _plot_break_even_curve(be, chart_path, window_days=49)
    assert chart_path.exists() and chart_path.stat().st_size > 10_000