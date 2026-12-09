from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from phenostress.contracts.models import (
    EvaluationConfig,
    ExplainConfig,
    StudyConfig,
)
from phenostress.services.experiment_service import ExperimentService, explain_prediction


def test_EXP01_shap_runs_cleanly_and_exports_parquet_and_importance_csv(tmp_path: Path) -> None:
    """
    EXP01: SHAP executes cleanly on synthetic data across population_ridge, random_forest,
    and adaptive_gate_reference, exporting `shap_values.parquet` and `feature_importance.csv`
    with both global and participant-level mean(|SHAP|) summaries.
    """
    cfg = StudyConfig(
        data_mode="synthetic",
        seed=7,
        evaluation=EvaluationConfig(
            scenario="known_participant_future",
            split="chronological",
            enable_shap=True,
            bootstrap_iterations=100,
        ),
    )
    svc = ExperimentService(workspace_dir=tmp_path / "ws_exp01")
    res, _, manifest = svc.run_synthetic_demo(study_config=cfg, scenario="small")

    assert res.status in ("ok", "warning")
    assert manifest is not None
    assert "shap_values.parquet" in manifest.artifacts
    assert "feature_importance.csv" in manifest.artifacts

    shap_df = pd.read_parquet(manifest.artifacts["shap_values.parquet"])
    fi_df = pd.read_csv(
        manifest.artifacts["feature_importance.csv"],
        dtype={"participant_id": "string"},
        encoding="utf-8",
    )

    assert not shap_df.empty
    assert not fi_df.empty

    explained_models = set(shap_df["model_id"].unique())
    assert {"population_ridge", "random_forest", "adaptive_gate_reference"}.issubset(
        explained_models
    )

    # Background MUST strictly come from train split (zero test leakage, Section 13)
    assert (shap_df["background_split"] == "train").all()
    assert (shap_df["data_mode"] == "synthetic").all()
    assert np.isfinite(shap_df["shap_value"].to_numpy(dtype=float)).all()

    # Global AND participant-level importance must both be present
    assert set(fi_df["scope"].unique()) == {"global", "participant"}
    global_fi = fi_df[fi_df["scope"] == "global"]
    part_fi = fi_df[fi_df["scope"] == "participant"]

    assert (global_fi["participant_id"] == "ALL").all()
    assert part_fi["participant_id"].nunique() == shap_df["participant_id"].nunique()
    assert (global_fi["mean_abs_shap"] >= 0.0).all()
    assert (part_fi["mean_abs_shap"] >= 0.0).all()

    # Verify global mean_abs_shap matches direct calculation from raw shap_values.parquet
    ridge_raw = shap_df[shap_df["model_id"] == "population_ridge"]
    expected_top = (
        ridge_raw.assign(abs_val=ridge_raw["shap_value"].abs())
        .groupby("feature_name")["abs_val"]
        .mean()
    )
    ridge_global = global_fi[global_fi["model_id"] == "population_ridge"].set_index("feature_name")
    for fname, val in expected_top.items():
        assert np.isclose(ridge_global.loc[fname, "mean_abs_shap"], val, atol=1e-10)

    # Verify REPORT_FA.md includes SHAP section and remains strictly labeled synthetic
    report_md = Path(manifest.artifacts["REPORT_FA.md"]).read_text(encoding="utf-8")
    assert "SHAP" in report_md
    assert "مصنوعی" in report_md


def test_EXP02_shap_base_plus_sum_equals_model_prediction_for_all_models(tmp_path: Path) -> None:
    """
    EXP02: For EVERY explained row and EVERY explained model (population_ridge, random_forest,
    and final hybrid adaptive_gate_reference), `base_value + sum(shap_value)` MUST equal
    the model's exact `predicted_value` within strict numerical tolerance (1e-7).
    """
    cfg = StudyConfig(
        data_mode="synthetic",
        seed=7,
        evaluation=EvaluationConfig(
            scenario="known_participant_future",
            split="expanding_forward",
            n_temporal_folds=2,
            enable_shap=True,
            bootstrap_iterations=100,
        ),
    )
    svc = ExperimentService(workspace_dir=tmp_path / "ws_exp02")
    res, _, manifest = svc.run_synthetic_demo(study_config=cfg, scenario="small")

    assert res.status in ("ok", "warning")
    assert manifest is not None
    shap_df = pd.read_parquet(manifest.artifacts["shap_values.parquet"])
    preds_df = pd.read_csv(
        manifest.artifacts["predictions.csv"],
        dtype={"participant_id": "string"},
        encoding="utf-8",
    )

    # 1. Verify exact local additivity inside shap_values.parquet for every single prediction
    grouped = (
        shap_df.groupby(
            ["fold_id", "model_id", "participant_id", "origin_date"], as_index=False
        )
        .agg(
            shap_sum=("shap_value", "sum"),
            base_value=("base_value", "first"),
            predicted_value=("predicted_value", "first"),
        )
    )
    reconstructed = grouped["base_value"].to_numpy(dtype=float) + grouped["shap_sum"].to_numpy(
        dtype=float
    )
    predicted = grouped["predicted_value"].to_numpy(dtype=float)

    max_abs_diff = float(np.max(np.abs(reconstructed - predicted)))
    assert max_abs_diff < 1e-7, f"SHAP additivity violated! max_abs_diff={max_abs_diff}"

    # 2. Cross-check predicted_value in shap_values.parquet matches predictions.csv identically
    merged = pd.merge(
        grouped,
        preds_df[
            ["fold_id", "model_id", "participant_id", "origin_date", "predicted_value"]
        ].rename(columns={"predicted_value": "pred_csv"}),
        on=["fold_id", "model_id", "participant_id", "origin_date"],
        how="inner",
    )
    assert len(merged) == len(grouped)
    np.testing.assert_allclose(
        merged["predicted_value"].to_numpy(dtype=float),
        merged["pred_csv"].to_numpy(dtype=float),
        atol=1e-9,
    )


def test_SHAP01_and_SHAP02_service_contract_and_model_label_separation(tmp_path: Path) -> None:
    """
    SHAP01: Explanation for population_ridge is returned with exact model_id='population_ridge'
            and distinct from adaptive_gate_reference (never mislabeled as full hybrid).
    SHAP02: When SHAP is disabled or no artifact exists, explain_prediction returns
            status='disabled' with values=None and zero fabricated outputs.
    """
    # 1. Run with SHAP enabled -> service.explain_prediction returns real additive explanation
    cfg_on = StudyConfig(
        data_mode="synthetic",
        seed=7,
        evaluation=EvaluationConfig(enable_shap=True, bootstrap_iterations=100),
    )
    svc = ExperimentService(workspace_dir=tmp_path / "ws_shap01")
    res_on, _, man_on = svc.run_synthetic_demo(study_config=cfg_on, scenario="small")
    assert man_on is not None
    shap_df = pd.read_parquet(man_on.artifacts["shap_values.parquet"])

    sample_row = shap_df[shap_df["model_id"] == "population_ridge"].iloc[0]
    pred_id = f"{sample_row['participant_id']}|{sample_row['origin_date']}"

    exp_pop = svc.explain_prediction(
        run_id=res_on.run_id,
        prediction_id=pred_id,
        explain_config=ExplainConfig(model_id="population_ridge"),
    )
    assert exp_pop.status == "ok"
    assert exp_pop.model_id == "population_ridge"
    assert exp_pop.values is not None and len(exp_pop.values) > 0
    assert exp_pop.details["reconstruction_error"] < 1e-7
    assert "personal_delta" not in exp_pop.values

    exp_hyb = svc.explain_prediction(
        run_id=res_on.run_id,
        prediction_id=pred_id,
        explain_config=ExplainConfig(model_id="adaptive_gate_reference"),
    )
    assert exp_hyb.status == "ok"
    assert exp_hyb.model_id == "adaptive_gate_reference"
    assert exp_hyb.values is not None
    assert "personal_delta" in exp_hyb.values
    assert exp_hyb.details["reconstruction_error"] < 1e-7

    # 2. Run with SHAP disabled (--no-shap) -> SHAP02: disabled, no shap_values.parquet, no fake values
    cfg_off = StudyConfig(
        data_mode="synthetic",
        seed=7,
        evaluation=EvaluationConfig(enable_shap=False, bootstrap_iterations=100),
    )
    res_off, _, man_off = svc.run_synthetic_demo(study_config=cfg_off, scenario="small")
    assert man_off is not None
    assert "shap_values.parquet" not in man_off.artifacts

    exp_disabled = svc.explain_prediction(
        run_id=res_off.run_id,
        prediction_id=pred_id,
        explain_config=ExplainConfig(model_id="population_ridge"),
    )
    assert exp_disabled.status == "disabled"
    assert exp_disabled.values is None

    # Standalone call without run_dir remains disabled (SHAP02) and core remains GUI-free
    standalone = explain_prediction("missing_run", pred_id, ExplainConfig())
    assert standalone.status == "disabled"
    assert standalone.values is None
    assert "PySide6" not in sys.modules
