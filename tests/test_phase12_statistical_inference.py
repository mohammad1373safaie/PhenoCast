"""
Phase 12 TDD tests for Cluster Bootstrap 95% CI and Paired Wilcoxon + Holm-Bonferroni.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phenostress.analysis.statistical_inference import (
    cluster_bootstrap_ci,
    holm_bonferroni_adjust,
    paired_wilcoxon_holm,
    run_statistical_inference_suite,
)


def _make_synthetic_predictions(n_participants: int = 40, days_per_user: int = 12, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_participants):
        pid = f"S{i:03d}"
        # Give unequal day counts to verify participant-level macro averaging vs overall
        n_days = days_per_user + (i % 5)
        y_true = rng.normal(loc=4.0 + 0.05 * i, scale=1.0, size=n_days)
        # Model A is systematically more accurate than Model B across almost all students
        err_a = rng.normal(loc=0.0, scale=0.45, size=n_days)
        err_b = rng.normal(loc=0.0, scale=0.85, size=n_days)
        err_c = rng.normal(loc=0.0, scale=0.86, size=n_days)
        for d in range(n_days):
            rows.append(
                {
                    "participant_id": pid,
                    "date": f"2026-01-{d + 1:02d}",
                    "observed_target": float(y_true[d]),
                    "Model_A": float(y_true[d] + err_a[d]),
                    "Model_B": float(y_true[d] + err_b[d]),
                    "Model_C": float(y_true[d] + err_c[d]),
                }
            )
    return pd.DataFrame(rows)


def test_holm_bonferroni_exact_stepdown_and_monotonicity() -> None:
    raw = [0.01, 0.04, 0.03, 0.20, np.nan]
    # Sorted valid (m=4): 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> max=0.09), 0.20 (*1=0.20)
    adj = holm_bonferroni_adjust(raw)
    assert np.isclose(adj[0], 0.04)
    assert np.isclose(adj[2], 0.09)
    assert np.isclose(adj[1], 0.09)  # monotonicity enforced
    assert np.isclose(adj[3], 0.20)
    assert np.isnan(adj[4])


def test_cluster_bootstrap_ci_brackets_point_estimate_and_is_deterministic() -> None:
    df = _make_synthetic_predictions(n_participants=40, seed=11)
    ci1 = cluster_bootstrap_ci(df, ["Model_A", "Model_B", "Model_C"], n_boot=500, seed=42)
    ci2 = cluster_bootstrap_ci(df, ["Model_A", "Model_B", "Model_C"], n_boot=500, seed=42)

    pd.testing.assert_frame_equal(ci1, ci2)
    assert ci1.loc[0, "model"] == "Model_A"

    for _, row in ci1.iterrows():
        assert row["macro_mae_ci_low"] < row["participant_macro_mae"] < row["macro_mae_ci_high"]
        assert row["overall_mae_ci_low"] < row["overall_mae"] < row["overall_mae_ci_high"]
        assert row["overall_rmse_ci_low"] < row["overall_rmse"] < row["overall_rmse_ci_high"]
        assert row["n_participants"] == 40


def test_paired_wilcoxon_holm_detects_true_gain_and_handles_identical_models() -> None:
    df = _make_synthetic_predictions(n_participants=35, seed=21)
    df["Model_A_Clone"] = df["Model_A"]

    res = paired_wilcoxon_holm(
        df,
        ["Model_A", "Model_A_Clone", "Model_B", "Model_C"],
        reference_model="Model_A",
    )
    row_b = res[res["model_b"] == "Model_B"].iloc[0]
    row_clone = res[res["model_b"] == "Model_A_Clone"].iloc[0]

    assert row_b["mean_diff_mae"] < 0.0
    assert row_b["pct_participants_a_better"] > 80.0
    assert row_b["p_holm"] < 0.01
    assert bool(row_b["significant_holm_05"]) is True
    assert row_b["rank_biserial_r"] < -0.5

    assert np.isclose(row_clone["mean_diff_mae"], 0.0)
    assert np.isclose(row_clone["p_raw"], 1.0)
    assert np.isclose(row_clone["p_holm"], 1.0)
    assert bool(row_clone["significant_holm_05"]) is False


def test_run_statistical_inference_suite_writes_expected_csvs(tmp_path: Path) -> None:
    df = _make_synthetic_predictions(n_participants=25, seed=99)
    # Inject a few NaNs to verify robustness
    df.loc[0, "Model_B"] = np.nan
    df.loc[1, "observed_target"] = np.nan

    out = run_statistical_inference_suite(
        df,
        ["Model_A", "Model_B", "Model_C"],
        output_dir=tmp_path,
        n_boot=200,
        seed=42,
    )
    assert (tmp_path / "cluster_bootstrap_ci.csv").exists()
    assert (tmp_path / "wilcoxon_vs_best_holm.csv").exists()
    assert (tmp_path / "pairwise_wilcoxon_holm.csv").exists()
    assert len(out["cluster_bootstrap_ci"]) == 3
    assert len(out["wilcoxon_vs_best_holm"]) == 2
    assert len(out["pairwise_wilcoxon_holm"]) == 3