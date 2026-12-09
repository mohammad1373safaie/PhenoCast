from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from phenostress.contracts.models import (
    CutoffPolicy,
    EvaluationConfig,
    ExperimentConfig,
    FeatureConfig,
    StudyConfig,
)
from phenostress.data.importer import import_dataset
from phenostress.data.synthetic import SyntheticSpec, generate_synthetic_dataset
from phenostress.features.builder import build_features
from phenostress.modeling.baselines import is_catboost_available
from phenostress.modeling.comparison import compute_pairwise_cluster_bootstrap
from phenostress.modeling.runner import ALL_REFERENCE_MODELS, run_experiment
from phenostress.services.experiment_service import ExperimentService


def _make_multifold_config(split_mode: str = "expanding_forward", n_folds: int = 3) -> StudyConfig:
    return StudyConfig(
        data_mode="synthetic",
        seed=7,
        evaluation=EvaluationConfig(
            scenario="known_participant_future",
            split=split_mode,
            n_temporal_folds=n_folds,
            bootstrap_iterations=200,
        ),
    )


def test_TIME01_multifold_future_target_mutation_leaves_earlier_predictions_identical() -> None:
    """TIME01 across expanding_forward multi-fold splits: mutating future targets never affects prior predictions."""
    cfg = _make_multifold_config("expanding_forward", n_folds=3)
    bundle = generate_synthetic_dataset(
        SyntheticSpec(scenario_name="small", n_participants=10, n_days=60, seed=7)
    )
    df_orig = bundle.data.copy()
    sorted_dates = sorted(df_orig["date"].unique())
    mutation_date = sorted_dates[-4]

    df_mut = df_orig.copy()
    df_mut.loc[df_mut["date"] >= mutation_date, "stress"] = 10.0

    fset_a = build_features(import_dataset(df_orig, None, cfg).dataset)
    fset_b = build_features(import_dataset(df_mut, None, cfg).dataset)

    res_a = run_experiment(fset_a, ExperimentConfig(study_config=cfg, run_id="p3_time01_a"))
    res_b = run_experiment(fset_b, ExperimentConfig(study_config=cfg, run_id="p3_time01_b"))
    assert res_a.predictions is not None and res_b.predictions is not None

    pa = res_a.predictions[res_a.predictions["origin_date"] < mutation_date].sort_values(
        ["fold_id", "model_id", "participant_id", "origin_date"]
    )
    pb = res_b.predictions[res_b.predictions["origin_date"] < mutation_date].sort_values(
        ["fold_id", "model_id", "participant_id", "origin_date"]
    )
    assert len(pa) == len(pb) and len(pa) > 0
    np.testing.assert_allclose(
        pa["predicted_value"].to_numpy(dtype=float),
        pb["predicted_value"].to_numpy(dtype=float),
        atol=1e-12,
        equal_nan=True,
    )


def test_TIME02_late_received_record_excluded_from_features_and_personal_residuals() -> None:
    """TIME02: Record arriving after cutoff_at cannot enter features OR personal residual bias before arrival."""
    cfg = StudyConfig(data_mode="synthetic", seed=7)
    df = pd.DataFrame(
        {
            "participant_id": ["001"] * 4,
            "date": ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"],
            "stress": [5.0, 9.0, 4.0, 6.0],
            "quality_coverage": [0.8, 0.8, 0.8, 0.8],
            "feature_activity": [40.0, 95.0, 50.0, 55.0],
            # Nov 2 record arrives late on Nov 4 (after both Nov 2 and Nov 3 cutoffs!)
            "received_at": [
                "2026-11-01T21:00:00",
                "2026-11-04T10:00:00",
                "2026-11-03T21:00:00",
                "2026-11-04T21:00:00",
            ],
        }
    )
    imp = import_dataset(df, None, cfg)
    assert imp.dataset is not None
    fset = build_features(
        imp.dataset,
        FeatureConfig(),
        CutoffPolicy(cutoff_hour=22, cutoff_minute=0, cutoff_second=0),
    )
    tbl = fset.table.set_index("origin_date")

    # At Nov 2 (22:00): Nov 2 data has NOT arrived yet -> masked NaN
    assert pd.isna(tbl.loc["2026-11-02", "feature_stress_today"])
    assert pd.isna(tbl.loc["2026-11-02", "feature_activity"])
    # At Nov 3 (22:00): Nov 2 data STILL has NOT arrived (arrives Nov 4 10:00) -> lag1 MUST be NaN!
    assert pd.isna(tbl.loc["2026-11-03", "feature_stress_lag1"])
    # At Nov 4 (22:00): Nov 2 data has arrived -> history_days includes all 4 observed stress values
    assert tbl.loc["2026-11-04", "feature_history_days"] == 4.0


def test_TIME03_multifold_expanding_and_rolling_purge_boundaries_and_export_parquet(
    tmp_path: Path,
) -> None:
    """
    TIME03: Both expanding_forward and rolling_forward MUST purge every train/val and val/test
    boundary crossing, keep non-overlapping forward test windows, and write split_assignments.parquet.
    """
    for split_mode in ("expanding_forward", "rolling_forward"):
        cfg = _make_multifold_config(split_mode=split_mode, n_folds=3)
        svc = ExperimentService(workspace_dir=tmp_path / f"ws_{split_mode}")
        res, _, manifest = svc.run_synthetic_demo(study_config=cfg, scenario="small")

        assert res.status in ("ok", "warning")
        assert manifest is not None
        assert "split_assignments.parquet" in manifest.artifacts

        sa = pd.read_parquet(manifest.artifacts["split_assignments.parquet"])
        assert sa["fold_id"].nunique() == 3

        prev_test_end: str | None = None
        for fold_meta in res.run_metadata["folds"]:
            fid = fold_meta["fold_id"]
            f_sa = sa[sa["fold_id"] == fid]

            # Strict boundary purge check on EVERY fold
            train_part = f_sa[f_sa["split"] == "train"]
            val_part = f_sa[f_sa["split"] == "validation"]
            test_part = f_sa[f_sa["split"] == "test"]
            purged_part = f_sa[f_sa["split"] == "purged"]

            assert len(purged_part) > 0
            assert (train_part["target_date"] < fold_meta["val_start_date"]).all()
            assert (val_part["target_date"] < fold_meta["test_start_date"]).all()
            assert (test_part["origin_date"] >= fold_meta["test_start_date"]).all()

            # Forward non-overlapping test windows
            if prev_test_end is not None:
                assert fold_meta["test_start_date"] > prev_test_end
            prev_test_end = fold_meta["test_end_date"]

        # Verify all 7 reference baseline models executed cleanly
        executed = set(res.run_metadata["models_executed"])
        assert set(ALL_REFERENCE_MODELS).issubset(executed)


def test_EVAL01_reproducible_multifold_and_unseen_participant(tmp_path: Path) -> None:
    """EVAL01: Multi-fold and unseen_participant runs with identical seed=7 produce identical metrics & bootstrap CIs."""
    for scenario, split in (
        ("known_participant_future", "expanding_forward"),
        ("unseen_participant", "chronological"),
    ):
        cfg = StudyConfig(
            data_mode="synthetic",
            seed=7,
            evaluation=EvaluationConfig(
                scenario=scenario,
                split=split,
                n_temporal_folds=3,
                n_participant_folds=3,
                bootstrap_iterations=200,
            ),
        )
        svc = ExperimentService(workspace_dir=tmp_path / f"ws_{scenario}")
        r1, _, _ = svc.run_synthetic_demo(study_config=cfg, scenario="small")
        r2, _, _ = svc.run_synthetic_demo(study_config=cfg, scenario="small")

        assert r1.metrics is not None and r2.metrics is not None
        assert r1.pairwise_comparisons is not None and r2.pairwise_comparisons is not None

        m1 = r1.metrics.sort_values(["split", "model_id"]).reset_index(drop=True)
        m2 = r2.metrics.sort_values(["split", "model_id"]).reset_index(drop=True)
        np.testing.assert_allclose(
            m1["participant_macro_mae"].to_numpy(dtype=float),
            m2["participant_macro_mae"].to_numpy(dtype=float),
            atol=1e-12,
            equal_nan=True,
        )
        p1 = r1.pairwise_comparisons.sort_values("candidate_model_id").reset_index(drop=True)
        p2 = r2.pairwise_comparisons.sort_values("candidate_model_id").reset_index(drop=True)
        np.testing.assert_allclose(
            p1[["delta_macro_mae", "ci_95_low", "ci_95_high"]].to_numpy(dtype=float),
            p2[["delta_macro_mae", "ci_95_low", "ci_95_high"]].to_numpy(dtype=float),
            atol=1e-12,
            equal_nan=True,
        )


def test_EVAL02_pairwise_cluster_bootstrap_uses_equal_participant_weight_and_common_days() -> None:
    """
    EVAL02 + Section 12.2: Pairwise cluster bootstrap aligns strictly on common eligible days
    and gives equal weight to participants with unequal follow-up lengths.
    """
    # Participant 001: 20 common days -> base err=2.0, cand err=1.0 (diff = -1.0)
    # Participant 002:  4 common days -> base err=2.0, cand err=5.0 (diff = +3.0)
    # Equal-participant macro delta MUST be (-1.0 + 3.0) / 2 = +1.0 (NOT row-weighted -0.333!)
    rows = []
    for pid, n_days, cand_pred in (("001", 20, 4.0), ("002", 4, 0.0)):
        for d in range(n_days):
            day_str = f"2026-11-{d + 1:02d}"
            rows.append(
                {
                    "fold_id": "fold_1",
                    "split": "test",
                    "model_id": "population_ridge",
                    "participant_id": pid,
                    "origin_date": day_str,
                    "known_participant": True,
                    "observed_target": 5.0,
                    "predicted_value": 3.0,  # abs err = 2.0
                    "score_eligible": True,
                }
            )
            rows.append(
                {
                    "fold_id": "fold_1",
                    "split": "test",
                    "model_id": "adaptive_gate_reference",
                    "participant_id": pid,
                    "origin_date": day_str,
                    "known_participant": True,
                    "observed_target": 5.0,
                    "predicted_value": cand_pred,  # 001: err=1.0, 002: err=5.0
                    "score_eligible": True,
                }
            )

    # Extra row where candidate has NO prediction (ineligible) -> must be excluded from common days
    rows.append(
        {
            "fold_id": "fold_1",
            "split": "test",
            "model_id": "population_ridge",
            "participant_id": "001",
            "origin_date": "2026-11-28",
            "known_participant": True,
            "observed_target": 5.0,
            "predicted_value": 0.0,
            "score_eligible": True,
        }
    )
    rows.append(
        {
            "fold_id": "fold_1",
            "split": "test",
            "model_id": "adaptive_gate_reference",
            "participant_id": "001",
            "origin_date": "2026-11-28",
            "known_participant": True,
            "observed_target": 5.0,
            "predicted_value": np.nan,
            "score_eligible": False,
        }
    )

    pw = compute_pairwise_cluster_bootstrap(
        pd.DataFrame(rows),
        baseline_model_id="population_ridge",
        candidate_model_ids=["adaptive_gate_reference"],
        n_bootstrap=300,
        seed=7,
    )
    assert len(pw) == 1
    row = pw.iloc[0]
    assert int(row["n_common_participants"]) == 2
    assert int(row["n_common_rows"]) == 24
    assert np.isclose(row["baseline_macro_mae_common"], 2.0, atol=1e-12)
    assert np.isclose(row["candidate_macro_mae_common"], 3.0, atol=1e-12)
    assert np.isclose(row["delta_macro_mae"], 1.0, atol=1e-12)
    assert row["candidate_coverage_rate"] < row["baseline_coverage_rate"]


def test_EVAL03_unseen_participant_zero_leakage_and_history_stage_breakdown(tmp_path: Path) -> None:
    """
    EVAL03: Held-out new students MUST NEVER enter population training or gate calibration.
    Mutating a held-out student's stress MUST leave that fold's population Ridge intercept
    and adaptive gate beta 100% unchanged. Reports no_history vs with_history separately.
    """
    cfg = StudyConfig(
        data_mode="synthetic",
        seed=7,
        evaluation=EvaluationConfig(
            scenario="unseen_participant",
            split="chronological",
            n_participant_folds=3,
            bootstrap_iterations=200,
        ),
    )
    bundle = generate_synthetic_dataset(
        SyntheticSpec(scenario_name="small", n_participants=9, n_days=45, seed=7)
    )
    df_orig = bundle.data.copy()

    svc = ExperimentService(workspace_dir=tmp_path / "ws_eval03")
    res_a, _, man_a = svc.execute_pipeline(source=df_orig, study_config=cfg)
    assert res_a.status in ("ok", "warning")
    assert man_a is not None
    assert "history_stage_metrics.csv" in man_a.artifacts
    assert "split_assignments.parquet" in man_a.artifacts

    sa = pd.read_parquet(man_a.artifacts["split_assignments.parquet"])
    assert len(res_a.run_metadata["folds"]) == 3

    # Verify strict participant isolation in every fold
    for fold_meta in res_a.run_metadata["folds"]:
        fid = fold_meta["fold_id"]
        held_out = set(fold_meta["held_out_participants"])
        f_sa = sa[sa["fold_id"] == fid]
        train_pids = set(f_sa.loc[f_sa["split"] == "train", "participant_id"].astype(str))
        val_pids = set(f_sa.loc[f_sa["split"] == "validation", "participant_id"].astype(str))
        test_pids = set(f_sa.loc[f_sa["split"] == "test", "participant_id"].astype(str))

        assert held_out == test_pids
        assert held_out.isdisjoint(train_pids)
        assert held_out.isdisjoint(val_pids)
        assert (f_sa.loc[f_sa["split"] == "test", "known_participant"] == False).all()  # noqa: E712

    # Direct anti-leakage proof: radically mutate one held-out student from fold 1
    target_held_out_pid = res_a.run_metadata["folds"][0]["held_out_participants"][0]
    df_mut = df_orig.copy()
    df_mut.loc[df_mut["participant_id"] == target_held_out_pid, "stress"] = 10.0

    fset_mut = build_features(import_dataset(df_mut, None, cfg).dataset)
    res_b = run_experiment(fset_mut, ExperimentConfig(study_config=cfg))

    fold0_a = res_a.run_metadata["folds"][0]["fitted_parameters"]
    fold0_b = res_b.run_metadata["folds"][0]["fitted_parameters"]
    assert np.isclose(fold0_a["ridge_intercept"], fold0_b["ridge_intercept"], atol=1e-12)
    np.testing.assert_allclose(
        fold0_a["adaptive_gate_beta"],
        fold0_b["adaptive_gate_beta"],
        atol=1e-12,
    )

    # Verify separate reporting for no_history (cold start) and with_history
    hs = res_a.history_stage_metrics
    assert hs is not None and not hs.empty
    stages_present = set(hs["history_stage"].unique())
    assert "no_history" in stages_present
    assert "with_history" in stages_present

    # At no_history, adaptive gate MUST fall back cleanly (personal_weight == 0)
    gate_no_hist = hs[
        (hs["model_id"] == "adaptive_gate_reference") & (hs["history_stage"] == "no_history")
    ]
    assert len(gate_no_hist) == 1
    assert np.isclose(gate_no_hist.iloc[0]["mean_personal_weight"], 0.0, atol=1e-12)


def test_SCI01_worse_proposed_model_reported_honestly_without_manipulation(tmp_path: Path) -> None:
    """
    SCI01: Construct a synthetic dataset where personal bias REVERSES sign in the test period
    so `adaptive_gate_reference` is genuinely WORSE than `population_ridge` / `persistence`.
    Verify the engine reports the exact worse MAE and honest Persian verdict with zero manipulation.
    """
    rng = np.random.default_rng(123)
    start = date(2026, 9, 1)
    n_days = 50
    rows = []
    # Train+Val (first 40 days): participant offsets are strong & consistent (+2.5 / -2.5)
    # Test (last 10 days): participant offsets abruptly flip sign (-2.5 / +2.5) -> historical
    # personal bias actively hurts predictions on the early test days!
    for p_idx in range(1, 9):
        pid = f"{p_idx:03d}"
        sign = 1.0 if p_idx % 2 == 0 else -1.0
        for d in range(n_days):
            cur_d = start + timedelta(days=d)
            offset = (2.2 * sign) if d < 40 else (-2.2 * sign)
            stress = float(np.clip(5.0 + offset + rng.normal(0.0, 0.25), 0.0, 10.0))
            rows.append(
                {
                    "participant_id": pid,
                    "date": cur_d.isoformat(),
                    "stress": round(stress, 3),
                    "quality_coverage": 0.9,
                    "feature_activity": round(float(50.0 + rng.normal(0.0, 5.0)), 2),
                }
            )

    cfg = StudyConfig(
        data_mode="synthetic",
        seed=7,
        evaluation=EvaluationConfig(
            scenario="known_participant_future",
            split="chronological",
            bootstrap_iterations=200,
            comparison_baseline_model="persistence",
        ),
    )
    svc = ExperimentService(workspace_dir=tmp_path / "ws_sci01")
    res, _, manifest = svc.execute_pipeline(source=pd.DataFrame(rows), study_config=cfg)
    assert res.status in ("ok", "warning")
    assert res.metrics is not None and res.pairwise_comparisons is not None and manifest is not None

    test_m = res.metrics[res.metrics["split"] == "test"].set_index("model_id")
    gate_mae = float(test_m.loc["adaptive_gate_reference", "participant_macro_mae"])
    pers_mae = float(test_m.loc["persistence", "participant_macro_mae"])

    # In this adversarial regime-flip dataset, adaptive_gate_reference MUST be worse than persistence
    assert gate_mae > pers_mae

    pw = res.pairwise_comparisons.set_index("candidate_model_id")
    gate_pw = pw.loc["adaptive_gate_reference"]
    assert float(gate_pw["delta_macro_mae"]) > 0.0
    assert "ضعیف‌تر" in str(gate_pw["verdict_fa"])

    report_md = Path(manifest.artifacts["REPORT_FA.md"]).read_text(encoding="utf-8")
    assert "ضعیف‌تر" in report_md


def test_optional_catboost_graceful_handling() -> None:
    """Section 12: Optional CatBoost runs cleanly if installed, or skips with explicit warning & zero fake outputs."""
    cfg = StudyConfig(
        data_mode="synthetic",
        seed=7,
        evaluation=EvaluationConfig(include_optional_models=True, bootstrap_iterations=100),
    )
    bundle = generate_synthetic_dataset(
        SyntheticSpec(scenario_name="small", n_participants=8, n_days=40, seed=7)
    )
    fset = build_features(import_dataset(bundle.data, None, cfg).dataset)
    res = run_experiment(fset, ExperimentConfig(study_config=cfg))
    assert res.status in ("ok", "warning")

    cb_status = res.run_metadata["optional_models_status"]["catboost"]
    assert cb_status["requested"] is True
    if is_catboost_available():
        assert cb_status["executed"] is True
        assert "catboost" in res.run_metadata["models_executed"]
    else:
        assert cb_status["executed"] is False
        assert "catboost" not in res.run_metadata["models_executed"]
        assert any("CatBoost" in w for w in res.warnings)
