from __future__ import annotations

import numpy as np
import pandas as pd

from phenostress.contracts.models import (
    CutoffPolicy,
    ExperimentConfig,
    FeatureConfig,
    StudyConfig,
)
from phenostress.data.importer import import_dataset
from phenostress.data.synthetic import SyntheticSpec, generate_synthetic_dataset
from phenostress.features.builder import build_features
from phenostress.modeling.runner import run_experiment
from phenostress.modeling.splitter import assign_chronological_splits


def test_TIME01_future_target_mutation_does_not_change_earlier_predictions() -> None:
    """
    TIME01: Modifying stress values on future dates in the test set MUST NOT alter
    ANY model's predictions for origin_date strictly prior to the mutated date.
    """
    cfg = StudyConfig(data_mode="synthetic", seed=7)
    bundle = generate_synthetic_dataset(
        SyntheticSpec(scenario_name="small", n_participants=10, n_days=50, seed=7)
    )
    df_orig = bundle.data.copy()

    # Pick a date near the end of the test period and radically mutate stress on & after that date
    sorted_dates = sorted(df_orig["date"].unique())
    mutation_date = sorted_dates[-4]

    df_mut = df_orig.copy()
    mut_mask = df_mut["date"] >= mutation_date
    df_mut.loc[mut_mask, "stress"] = 9.99

    imp_a = import_dataset(df_orig, None, cfg)
    imp_b = import_dataset(df_mut, None, cfg)
    assert imp_a.dataset is not None and imp_b.dataset is not None

    fset_a = build_features(imp_a.dataset)
    fset_b = build_features(imp_b.dataset)

    res_a = run_experiment(fset_a, ExperimentConfig(study_config=cfg, run_id="time01_a"))
    res_b = run_experiment(fset_b, ExperimentConfig(study_config=cfg, run_id="time01_b"))

    assert res_a.predictions is not None and res_b.predictions is not None

    # Compare every single prediction with origin_date < mutation_date across ALL 7 models
    pa = res_a.predictions[res_a.predictions["origin_date"] < mutation_date].sort_values(
        ["model_id", "participant_id", "origin_date"]
    )
    pb = res_b.predictions[res_b.predictions["origin_date"] < mutation_date].sort_values(
        ["model_id", "participant_id", "origin_date"]
    )

    assert len(pa) == len(pb) and len(pa) > 0
    np.testing.assert_allclose(
        pa["predicted_value"].to_numpy(dtype=float),
        pb["predicted_value"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
        equal_nan=True,
    )


def test_TIME02_late_received_feature_excluded_before_cutoff() -> None:
    """TIME02: Observation arriving after cutoff_at MUST NOT enter that day's prediction features."""
    df = pd.DataFrame(
        {
            "participant_id": ["001", "001", "001"],
            "date": ["2026-11-01", "2026-11-02", "2026-11-03"],
            "stress": [5.0, 8.0, 4.0],
            "quality_coverage": [0.9, 0.9, 0.9],
            "feature_activity": [40.0, 99.0, 50.0],
            # Day 2 record arrived AFTER cutoff (22:00:00), at 23:30:00
            "received_at": [
                "2026-11-01T21:00:00",
                "2026-11-02T23:30:00",
                "2026-11-03T20:00:00",
            ],
        }
    )
    cfg = StudyConfig(data_mode="synthetic")
    imp = import_dataset(df, None, cfg)
    assert imp.dataset is not None

    policy = CutoffPolicy(cutoff_hour=22, cutoff_minute=0, cutoff_second=0)
    fset = build_features(imp.dataset, FeatureConfig(), policy)
    assert fset.table is not None

    tbl = fset.table.set_index("origin_date")
    # Day 2's late activity & stress must be masked out at Day 2 cutoff (22:00)
    assert pd.isna(tbl.loc["2026-11-02", "feature_activity"])
    assert pd.isna(tbl.loc["2026-11-02", "feature_stress_today"])
    # By Day 3 cutoff (22:00 on Nov 3), Day 2 record (arrived Nov 2 23:30) IS available as lag1
    assert tbl.loc["2026-11-03", "feature_stress_lag1"] == 8.0


def test_TIME03_boundary_target_purged_and_cannot_leak_into_training() -> None:
    """
    TIME03: A row crossing the train/validation boundary (target_date >= val_start_date)
    MUST be purged and mutating validation's first-day stress must not alter training weights.
    """
    cfg = StudyConfig(data_mode="synthetic", seed=7)
    bundle = generate_synthetic_dataset(
        SyntheticSpec(scenario_name="small", n_participants=10, n_days=50, seed=7)
    )
    df_orig = bundle.data.copy()

    imp_a = import_dataset(df_orig, None, cfg)
    assert imp_a.dataset is not None
    fset_a = build_features(imp_a.dataset)
    assert fset_a.table is not None

    split_info, split_errors = assign_chronological_splits(fset_a.table, cfg.evaluation)
    assert not split_errors and split_info is not None
    assert split_info.n_purged_train_val > 0
    assert split_info.n_purged_val_test > 0

    # Verify strictly no train row has target_date >= val_start_date
    check_df = fset_a.table.copy()
    check_df["split"] = split_info.split_series
    train_rows = check_df[check_df["split"] == "train"]
    assert (train_rows["target_date"] < split_info.val_start_date).all()

    val_rows = check_df[check_df["split"] == "validation"]
    assert (val_rows["target_date"] < split_info.test_start_date).all()

    # Mutate stress on val_start_date -> Population Ridge intercept & predictions MUST be identical
    df_mut = df_orig.copy()
    df_mut.loc[df_mut["date"] == split_info.val_start_date, "stress"] = 10.0

    imp_b = import_dataset(df_mut, None, cfg)
    assert imp_b.dataset is not None
    fset_b = build_features(imp_b.dataset)

    res_a = run_experiment(
        fset_a,
        ExperimentConfig(study_config=cfg, include_models=["population_ridge"]),
    )
    res_b = run_experiment(
        fset_b,
        ExperimentConfig(study_config=cfg, include_models=["population_ridge"]),
    )
    assert np.isclose(
        res_a.run_metadata["fitted_parameters"]["ridge_intercept"],
        res_b.run_metadata["fitted_parameters"]["ridge_intercept"],
        atol=1e-12,
    )
