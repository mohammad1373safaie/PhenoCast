from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from phenostress.analysis.kinematics import (
    compute_causal_predictive_baselines,
    compute_explanatory_decomposition,
    compute_kinematics_summary,
    plot_kinematics_figures,
)


def _make_simpson_longitudinal_df() -> pd.DataFrame:
    """
    Construct synthetic data exhibiting Simpson's paradox:
      - Between-person: participants with higher average sleep also have higher average stress (+r_between)
      - Within-person:  on days a participant sleeps LESS than their personal baseline, stress rises (-r_within)
    """
    rows = []
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=20, freq="D").strftime("%Y-%m-%d")
    for p_idx in range(6):
        pid = f"{p_idx + 1:03d}"
        person_sleep_mean = 5.5 + 0.6 * p_idx
        person_stress_mean = 2.0 + 1.0 * p_idx  # positive between-person slope
        for d_idx, dt in enumerate(dates):
            sleep_dev = float(np.sin(d_idx * 0.7) * 1.2 + rng.normal(0, 0.1))
            sleep_val = person_sleep_mean + sleep_dev
            # negative within-person slope (-0.8 * sleep_dev)
            stress_val = person_stress_mean - 0.8 * sleep_dev + float(rng.normal(0, 0.05))
            rows.append(
                {
                    "participant_id": pid,
                    "date": dt,
                    "stress": stress_val,
                    "feature_sleep_hours": sleep_val,
                    "feature_night_unlock_num": max(0.0, 5.0 - 1.5 * sleep_dev),
                }
            )
    return pd.DataFrame(rows)


def test_explanatory_decomposition_orthogonality() -> None:
    df = _make_simpson_longitudinal_df()
    decomp = compute_explanatory_decomposition(df, ["stress", "feature_sleep_hours"])

    # Exact reconstruction: between + within == observed
    recon = decomp["feature_sleep_hours__between"] + decomp["feature_sleep_hours__within"]
    assert np.allclose(recon, decomp["feature_sleep_hours"], atol=1e-12)

    # Strict orthogonality between person-mean and person-centered deviation
    corr = decomp["feature_sleep_hours__between"].corr(decomp["feature_sleep_hours__within"])
    assert abs(corr) < 1e-10


def test_causal_baseline_strict_zero_leakage() -> None:
    df = _make_simpson_longitudinal_df()
    base = compute_causal_predictive_baselines(df, ["feature_sleep_hours"], min_periods=3)

    # Perturb participant 001 on day 15 and after
    perturbed = df.copy()
    mask_future = (perturbed["participant_id"] == "001") & (perturbed["date"] >= "2026-01-15")
    perturbed.loc[mask_future, "feature_sleep_hours"] = 999.0
    recomp = compute_causal_predictive_baselines(perturbed, ["feature_sleep_hours"], min_periods=3)

    # Days before 2026-01-15 must be bit-for-bit identical
    mask_past = (base["participant_id"] == "001") & (base["date"] < "2026-01-15")
    assert np.allclose(
        base.loc[mask_past, "feature_sleep_hours__causal_baseline"],
        recomp.loc[mask_past, "feature_sleep_hours__causal_baseline"],
        equal_nan=True,
    )
    assert np.allclose(
        base.loc[mask_past, "feature_sleep_hours__causal_dev"],
        recomp.loc[mask_past, "feature_sleep_hours__causal_dev"],
        equal_nan=True,
    )


def test_kinematics_summary_icc_and_simpson_separation() -> None:
    df = _make_simpson_longitudinal_df()
    summary = compute_kinematics_summary(
        df,
        target_col="stress",
        behavioral_cols=["feature_sleep_hours", "feature_night_unlock_num"],
    )

    stress_row = summary[summary["variable"] == "stress"].iloc[0]
    assert 0.0 < stress_row["icc"] < 1.0
    assert stress_row["mean_rmssd"] > 0.0

    sleep_row = summary[summary["variable"] == "feature_sleep_hours"].iloc[0]
    # Recovers opposite signs cleanly!
    assert sleep_row["r_between_with_target"] > 0.90
    assert sleep_row["r_within_with_target"] < -0.90


def test_plot_kinematics_figures_generates_pngs(tmp_path: Path) -> None:
    df = _make_simpson_longitudinal_df()
    plots = plot_kinematics_figures(
        df,
        output_dir=tmp_path,
        target_col="stress",
        behavioral_cols=["feature_sleep_hours", "feature_night_unlock_num"],
        max_days=20,
    )
    assert len(plots) == 3
    for path in plots.values():
        assert path.exists()
        assert path.stat().st_size > 1000