from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from phenostress.modeling.geometric_gate_benchmark import (
    WeightedGeometricGateConfig,
    add_causal_within_person_deviations,
    compute_causal_quality_index,
    compute_causal_relative_reliability,
    compute_history_sufficiency,
    compute_weighted_geometric_gate,
    run_phase8_benchmark,
    slice_protocol_window,
)


def _make_synthetic_panel(n_participants: int = 8, n_days: int = 55) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.date_range("2026-01-01", periods=n_days, freq="D").strftime("%Y-%m-%d")
    rows = []
    for p in range(n_participants):
        pid = f"{p + 1:03d}"
        person_bias = (p - n_participants / 2.0) * 0.8
        prev_stress = 4.0 + person_bias
        for dt in dates:
            sleep_h = float(np.clip(7.0 + rng.normal(0, 1.0), 3.0, 10.0))
            night_u = float(max(0.0, 3.0 - 0.5 * (sleep_h - 7.0) + rng.normal(0, 1.0)))
            fpp_delay = 0.5 * np.log1p(night_u) + max(0.0, (8.0 - sleep_h) / 8.0)
            stress = float(
                np.clip(
                    0.45 * prev_stress + 0.55 * (4.0 + person_bias + 0.6 * fpp_delay) + rng.normal(0, 0.35),
                    0.0,
                    10.0,
                )
            )
            prev_stress = stress
            rows.append(
                {
                    "participant_id": pid,
                    "date": dt,
                    "stress": stress,
                    "quality_coverage": float(np.clip(0.80 + rng.normal(0, 0.1), 0.1, 1.0)),
                    "feature_ema_pam": float(np.clip(8.0 - 0.5 * stress, 1.0, 10.0)),
                    "feature_sleep_hours": sleep_h,
                    "feature_night_unlock_num": night_u,
                    "feature_fpp_circadian_delay": fpp_delay,
                }
            )
    return pd.DataFrame(rows)


def test_geometric_gate_cold_start_and_noise_guards() -> None:
    cfg = WeightedGeometricGateConfig(w_h=0.45, w_r=0.35, w_q=0.20, tau_days=10.0, alpha_max=0.85)
    h = compute_history_sufficiency(np.array([0.0, 10.0, 30.0, 30.0]), tau_days=cfg.tau_days)
    r = np.array([1.0, 1.0, 1.0, 1.0])
    q = np.array([1.0, 0.9, 0.9, 0.0])

    alpha = compute_weighted_geometric_gate(h, r, q, cfg)
    assert alpha[0] == 0.0
    assert alpha[3] == 0.0
    assert np.all(alpha <= cfg.alpha_max + 1e-12)
    assert alpha[2] > alpha[1] > 0.0


def test_one_sided_reliability_throttle_no_double_shrinkage() -> None:
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    df = pd.DataFrame(
        {
            "participant_id": ["001"] * 10,
            "origin_date": dates.strftime("%Y-%m-%d"),
            "target_date": (dates + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "observed_target": np.full(10, 6.0),
        }
    )
    # Case 1: Personal model is BETTER (error 0.5 vs 2.0) -> R_eff == 1.0 (no artificial penalty!)
    r_good = compute_causal_relative_reliability(
        df, np.full(10, 4.0), np.full(10, 1.5), ewma_lambda=0.85, min_personal_errors=5
    )
    assert np.allclose(r_good[:5], 0.5)
    assert np.isclose(r_good[-1], 1.0)

    # Case 2: Personal model is WORSE (error 3.0 vs 1.0) -> R_eff throttles down (~0.33)
    r_bad = compute_causal_relative_reliability(
        df, np.full(10, 5.0), np.full(10, -2.0), ewma_lambda=0.85, min_personal_errors=5
    )
    assert 0.25 < r_bad[-1] < 0.40


def test_causal_cdev_and_quality_zero_leakage() -> None:
    df = _make_synthetic_panel(n_participants=2, n_days=15)
    base_cdev = add_causal_within_person_deviations(df, min_periods=3)

    perturbed = df.copy()
    mask_future = (perturbed["participant_id"] == "001") & (perturbed["date"] >= "2026-01-10")
    perturbed.loc[mask_future, "feature_sleep_hours"] = 99.0
    pert_cdev = add_causal_within_person_deviations(perturbed, min_periods=3)

    mask_past = (base_cdev["participant_id"] == "001") & (base_cdev["date"] < "2026-01-10")
    assert np.allclose(
        base_cdev.loc[mask_past, "feature_sleep_hours__cdev"],
        pert_cdev.loc[mask_past, "feature_sleep_hours__cdev"],
        equal_nan=True,
    )

    dates = pd.date_range("2026-01-01", periods=12, freq="D")
    q_df = pd.DataFrame(
        {
            "participant_id": ["001"] * 12,
            "origin_date": dates.strftime("%Y-%m-%d"),
            "feature_stress_today": np.linspace(3.0, 7.0, 12),
            "feature_coverage": np.full(12, 0.8),
        }
    )
    q_base = compute_causal_quality_index(q_df, window_days=7)
    q_df_pert = q_df.copy()
    q_df_pert.loc[8:, "feature_coverage"] = 0.0
    assert np.allclose(q_base[:8], compute_causal_quality_index(q_df_pert, window_days=7)[:8])


def test_phase8_v2_49day_window_end_to_end_smoke(tmp_path: Path) -> None:
    df = _make_synthetic_panel(n_participants=8, n_days=55)
    sliced = slice_protocol_window(df, window_days=49)
    assert sliced.groupby("participant_id").size().max() <= 49

    results = run_phase8_benchmark(df, output_dir=tmp_path, ridge_alpha=10.0, window_days=49)
    # 5 stages x 2 backbones (Ridge + CatBoost/HistGBDT) = 10 rows
    assert len(results["stage_incremental_validity"]) == 10
    models = set(results["hybrid_gate_ablation"]["model"])
    assert "Hybrid_Geometric_Prior_v2" in models
    assert "Hybrid_Geometric_Tuned_v2" in models
    assert (tmp_path / "history_stage_breakdown.csv").exists()
    assert (tmp_path / "phase8_model_comparison.png").exists()