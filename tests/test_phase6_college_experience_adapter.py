from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phenostress.contracts.models import StudyConfig
from phenostress.data.college_experience_adapter import (
    CollegeExperienceAdapterConfig,
    build_college_experience_daily_table,
    compute_composite_features_fpp,
    load_college_experience_dataset,
)
from phenostress.features.builder import build_features


def _create_mini_college_experience_dir(root: Path) -> Path:
    ema_dir = root / "EMA"
    sens_dir = root / "Sensing"
    ema_dir.mkdir(parents=True, exist_ok=True)
    sens_dir.mkdir(parents=True, exist_ok=True)

    # Participant 001 has 4 EMA days (with a gap on 20170909)
    ema_df = pd.DataFrame(
        {
            "uid": ["001", "001", "001", "002"],
            "day": ["20170907", "20170908", "20170910", "20170907"],
            "stress": [2.0, 4.0, 3.0, 1.0],
            "pam": [7.0, 3.0, 5.0, 8.0],
            "phq4_score": [4.0, 7.0, 5.0, 2.0],
            "social_level": [3.0, 2.0, 4.0, 4.0],
            "avg_ema_spent_time": [35.0, 50.0, 40.0, 30.0],
        }
    )
    ema_df.to_csv(ema_dir / "general_ema.csv", index=False)

    # Sensing includes a sensor-only day (20170909), a low-coverage day, and a missing-quality day
    sens_df = pd.DataFrame(
        {
            "uid": ["001", "001", "001", "001", "002"],
            "day": ["20170907", "20170908", "20170909", "20170910", "20170907"],
            "is_ios": [1, 1, 1, 1, 0],
            "quality_activity": [18.0, 18.0, 2.0, np.nan, 20.0],
            "quality_loc": [18.0, 24.0, 2.0, np.nan, 20.0],
            "loc_home_dur": [28800.0, 36000.0, 14400.0, 28800.0, 21600.0],
            "loc_self_dorm_dur": [0.0, 3600.0, 0.0, 0.0, 7200.0],
            "loc_study_dur": [10800.0, 14400.0, 3600.0, 7200.0, 14400.0],
            "loc_dist_ep_0": [4500.0, 2100.0, 500.0, 3000.0, 6200.0],
            "loc_visit_num_ep_0": [4.0, 2.0, 1.0, 3.0, 5.0],
            "act_still_ep_0": [70000.0, 78000.0, 10000.0, 72000.0, 65000.0],
            "act_walking_ep_0": [12000.0, 6000.0, 1000.0, 9000.0, 15000.0],
            "act_running_ep_0": [300.0, 0.0, 0.0, 100.0, 600.0],
            "unlock_duration_ep_0": [4800.0, 7200.0, 1200.0, 3600.0, 4200.0],
            "unlock_num_ep_0": [55.0, 80.0, 10.0, 40.0, 45.0],
            "unlock_num_hr_0": [0.0, 4.0, 0.0, 1.0, 0.0],
            "unlock_num_hr_1": [0.0, 5.0, 0.0, 0.0, 0.0],
            "unlock_num_hr_2": [0.0, 3.0, 0.0, 0.0, 0.0],
            "unlock_num_hr_3": [0.0, 2.0, 0.0, 0.0, 0.0],
            "unlock_num_hr_4": [0.0, 0.0, 0.0, 0.0, 0.0],
            "unlock_num_hr_5": [0.0, 0.0, 0.0, 0.0, 0.0],
            "unlock_duration_hr_0": [0.0, 300.0, 0.0, 60.0, 0.0],
            "unlock_duration_hr_1": [0.0, 420.0, 0.0, 0.0, 0.0],
            "unlock_duration_hr_2": [0.0, 180.0, 0.0, 0.0, 0.0],
            "unlock_duration_hr_3": [0.0, 120.0, 0.0, 0.0, 0.0],
            "unlock_duration_hr_4": [0.0, 0.0, 0.0, 0.0, 0.0],
            "unlock_duration_hr_5": [0.0, 0.0, 0.0, 0.0, 0.0],
            "sleep_duration": [8.0, 5.0, 7.0, 7.5, 8.5],
            "sleep_start": [23.0, 26.0, 23.5, 24.0, 22.5],
            "sleep_end": [7.0, 7.0, 6.5, 7.5, 7.0],
        }
    )
    sens_df.to_csv(sens_dir / "sensing.csv", index=False)

    steps_df = pd.DataFrame(
        {
            "uid": ["001", "001", "002"],
            "day": ["20170907", "20170908", "20170907"],
            "step_ep_0": [11000, 5200, 13400],
        }
    )
    steps_df.to_csv(sens_dir / "steps.csv", index=False)
    return root


def test_date_id_normalization_and_outer_join(tmp_path: Path) -> None:
    root = _create_mini_college_experience_dir(tmp_path)
    df = build_college_experience_daily_table(
        root,
        config=CollegeExperienceAdapterConfig(min_stress_days=0),
    )

    # DATA01: Leading zeros preserved as string
    assert set(df["participant_id"].unique()) == {"001", "002"}
    # ISO date conversion from YYYYMMDD
    assert "2017-09-07" in set(df["date"])
    # DATA05: Sensor-only day (2017-09-09) is preserved with stress = NaN
    row_sep9 = df[(df["participant_id"] == "001") & (df["date"] == "2017-09-09")]
    assert len(row_sep9) == 1
    assert pd.isna(row_sep9["stress"].iloc[0])


def test_quality_coverage_and_fpp_coverage_guard(tmp_path: Path) -> None:
    root = _create_mini_college_experience_dir(tmp_path)
    df = build_college_experience_daily_table(
        root,
        config=CollegeExperienceAdapterConfig(min_stress_days=0, min_fpp_coverage=0.25),
    )

    # Normal high-coverage day -> finite feature++
    r_good = df[(df["participant_id"] == "001") & (df["date"] == "2017-09-08")].iloc[0]
    assert np.isclose(r_good["quality_coverage"], (18.0 / 24.0 + 24.0 / 24.0) / 2.0)
    assert np.isfinite(r_good["feature_fpp_focused_study"])
    assert np.isfinite(r_good["feature_fpp_circadian_delay"])

    # Low-coverage day (2/24 = 0.083 < 0.25) -> feature++ MUST be NaN, not 0.0
    r_low = df[(df["participant_id"] == "001") & (df["date"] == "2017-09-09")].iloc[0]
    assert r_low["quality_coverage"] < 0.25
    assert pd.isna(r_low["feature_fpp_focused_study"])
    assert pd.isna(r_low["feature_fpp_circadian_delay"])

    # Missing quality day (DATA04) -> quality_coverage and feature++ stay NaN
    r_miss = df[(df["participant_id"] == "001") & (df["date"] == "2017-09-10")].iloc[0]
    assert pd.isna(r_miss["quality_coverage"])
    assert pd.isna(r_miss["feature_fpp_focused_study"])
    assert pd.isna(r_miss["feature_fpp_circadian_delay"])


def test_feature_pp_strict_zero_leakage(tmp_path: Path) -> None:
    root = _create_mini_college_experience_dir(tmp_path)
    base_df = build_college_experience_daily_table(
        root,
        config=CollegeExperienceAdapterConfig(min_stress_days=0),
    )

    # Perturb all values on day t+1 (2017-09-08) and recompute feature++
    perturbed = base_df.copy()
    mask_future = (perturbed["participant_id"] == "001") & (perturbed["date"] == "2017-09-08")
    perturbed.loc[mask_future, "feature_study_dur_h"] = 999.0
    perturbed.loc[mask_future, "feature_night_unlock_num"] = 500.0
    perturbed.loc[mask_future, "feature_sleep_hours"] = 0.5
    recomputed = compute_composite_features_fpp(perturbed, min_fpp_coverage=0.25)

    # Day t (2017-09-07) must be bit-for-bit identical
    t_orig = base_df[(base_df["participant_id"] == "001") & (base_df["date"] == "2017-09-07")].iloc[0]
    t_new = recomputed[(recomputed["participant_id"] == "001") & (recomputed["date"] == "2017-09-07")].iloc[0]
    assert np.isclose(t_orig["feature_fpp_focused_study"], t_new["feature_fpp_focused_study"], equal_nan=True)
    assert np.isclose(t_orig["feature_fpp_circadian_delay"], t_new["feature_fpp_circadian_delay"], equal_nan=True)


def test_integration_with_import_and_build_features(tmp_path: Path) -> None:
    root = _create_mini_college_experience_dir(tmp_path)
    scfg = StudyConfig(study_id="test_ce", data_mode="real")
    imp = load_college_experience_dataset(
        root,
        study_config=scfg,
        adapter_config=CollegeExperienceAdapterConfig(min_stress_days=0),
    )
    assert imp.status in ("ok", "warning")
    assert imp.dataset is not None
    assert imp.participant_count == 2

    fset = build_features(imp.dataset)
    assert fset.status in ("ok", "warning")
    assert fset.table is not None
    assert "feature_fpp_focused_study" in fset.feature_columns
    assert "feature_fpp_circadian_delay" in fset.feature_columns
    assert "feature_night_unlock_num" in fset.feature_columns