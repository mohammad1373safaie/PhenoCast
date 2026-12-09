from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from phenostress.contracts.models import (
    ExperimentConfig,
    ExplainConfig,
    StudyConfig,
)
from phenostress.data.importer import import_dataset
from phenostress.data.synthetic import SyntheticSpec, generate_synthetic_dataset
from phenostress.features.builder import build_features
from phenostress.modeling.metrics import compute_evaluation_metrics
from phenostress.modeling.runner import run_experiment
from phenostress.services.experiment_service import ExperimentService, explain_prediction


def test_MODEL01_no_past_errors_falls_back_to_zero_personal_adjustment() -> None:
    """MODEL01: Rows with fewer than min_personal_errors MUST have personal_delta=0 and personal_weight=0."""
    cfg = StudyConfig(data_mode="synthetic", seed=7)
    bundle = generate_synthetic_dataset(
        SyntheticSpec(scenario_name="small", n_participants=8, n_days=45, seed=7)
    )
    imp = import_dataset(bundle.data, None, cfg)
    assert imp.dataset is not None
    fset = build_features(imp.dataset)
    res = run_experiment(fset, ExperimentConfig(study_config=cfg))
    assert res.predictions is not None

    gate_preds = res.predictions[res.predictions["model_id"] == "adaptive_gate_reference"]
    low_hist = gate_preds[gate_preds["past_errors_count"] < cfg.hybrid.min_personal_errors]
    assert len(low_hist) > 0
    assert (low_hist["personal_delta"] == 0.0).all()
    assert (low_hist["personal_weight"] == 0.0).all()
    np.testing.assert_allclose(
        low_hist["predicted_value"].to_numpy(dtype=float),
        low_hist["population_prediction"].to_numpy(dtype=float),
        atol=1e-12,
    )


def test_EVAL01_reproducible_identical_results_with_same_seed(tmp_path: Path) -> None:
    """EVAL01: Repeating full experiment with identical config & seed yields identical numerical outputs."""
    cfg = StudyConfig(data_mode="synthetic", seed=7)
    svc = ExperimentService(workspace_dir=tmp_path / "ws")

    res1, _, man1 = svc.run_synthetic_demo(study_config=cfg, scenario="small")
    res2, _, man2 = svc.run_synthetic_demo(study_config=cfg, scenario="small")

    assert res1.status in ("ok", "warning") and res2.status in ("ok", "warning")
    assert man1 is not None and man2 is not None
    assert res1.metrics is not None and res2.metrics is not None
    assert res1.predictions is not None and res2.predictions is not None

    # Metrics identical within 1e-12
    m1 = res1.metrics.sort_values(["split", "model_id"]).reset_index(drop=True)
    m2 = res2.metrics.sort_values(["split", "model_id"]).reset_index(drop=True)
    for col in ("participant_macro_mae", "participant_macro_rmse", "overall_mae", "coverage_rate"):
        np.testing.assert_allclose(
            m1[col].to_numpy(dtype=float),
            m2[col].to_numpy(dtype=float),
            atol=1e-12,
            equal_nan=True,
        )

    # All required Section 17 artifacts generated & labeled synthetic
    expected_files = {
        "metrics.csv",
        "per_person_metrics.csv",
        "predictions.csv",
        "run.json",
        "REPORT_FA.md",
        "quality_report.json",
        "provenance.json",
        "feature_dictionary.json",
    }
    assert expected_files.issubset(set(man1.artifacts.keys()))
    report_text = Path(man1.artifacts["REPORT_FA.md"]).read_text(encoding="utf-8")
    assert "مصنوعی" in report_text and "SYNTHETIC" in report_text.upper()


def test_EVAL02_equal_participant_macro_mae_with_unequal_follow_up() -> None:
    """
    EVAL02: Participants with different follow-up lengths MUST have equal weight
    in the primary metric `participant_macro_mae`.
    """
    # Participant 001: 20 days, error = 1.0
    # Participant 002:  4 days, error = 5.0
    # Overall MAE = (20*1 + 4*5) / 24 = 1.6667
    # Participant Macro MAE MUST be (1.0 + 5.0) / 2 = 3.0
    rows = []
    for d in range(20):
        rows.append(
            {
                "split": "test",
                "model_id": "population_ridge",
                "participant_id": "001",
                "known_participant": True,
                "observed_target": 5.0,
                "predicted_value": 4.0,
                "score_eligible": True,
                "personal_weight": 0.0,
            }
        )
    for d in range(4):
        rows.append(
            {
                "split": "test",
                "model_id": "population_ridge",
                "participant_id": "002",
                "known_participant": True,
                "observed_target": 8.0,
                "predicted_value": 3.0,
                "score_eligible": True,
                "personal_weight": 0.0,
            }
        )
    # Add an ineligible row & an unknown_participant row that MUST be ignored
    rows.append(
        {
            "split": "test",
            "model_id": "population_ridge",
            "participant_id": "003",
            "known_participant": False,
            "observed_target": 10.0,
            "predicted_value": 0.0,
            "score_eligible": True,
            "personal_weight": 0.0,
        }
    )

    metrics_df, per_person_df = compute_evaluation_metrics(pd.DataFrame(rows), data_mode="synthetic")
    assert len(metrics_df) == 1
    row = metrics_df.iloc[0]
    assert np.isclose(row["participant_macro_mae"], 3.0, atol=1e-12)
    assert np.isclose(row["overall_mae"], 40.0 / 24.0, atol=1e-12)
    assert int(row["n_participants_evaluated"]) == 2
    assert len(per_person_df) == 2


def test_SHAP02_explain_disabled_in_phase1_and_core_has_no_gui_import() -> None:
    """SHAP02 + UI decoupling: explain_prediction is explicitly disabled; PySide6 is not loaded by core."""
    exp = explain_prediction("run_1", "pred_1", ExplainConfig())
    assert exp.status == "disabled"
    assert exp.values is None
    assert "PySide6" not in sys.modules
