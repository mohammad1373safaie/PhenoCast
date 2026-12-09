from __future__ import annotations

import platform
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np
import pandas as pd
import scipy
import sklearn

from phenostress.contracts.config import compute_config_hash, validate_study_config
from phenostress.contracts.models import (
    ExperimentConfig,
    ExperimentResult,
    FeatureSet,
    StudyConfig,
)
from phenostress.explainability.shap_engine import (
    compute_fold_shap_explanations,
    summarize_feature_importance,
)
from phenostress.modeling.baselines import (
    fit_catboost_baseline,
    fit_population_ridge,
    fit_random_forest_baseline,
    is_catboost_available,
    predict_persistence,
    predict_rolling_mean_7d,
)
from phenostress.modeling.comparison import compute_pairwise_cluster_bootstrap
from phenostress.modeling.evaluation_schemes import (
    EvaluationFoldSpec,
    classify_history_stage,
    generate_forward_temporal_folds,
    generate_unseen_participant_folds,
)
from phenostress.modeling.hybrid import (
    apply_adaptive_gate,
    build_gate_input_matrix,
    compute_expanding_oos_train_predictions,
    compute_personal_residual_history,
    fit_adaptive_sigmoid_gate,
    fit_fixed_personal_weight,
)
from phenostress.modeling.metrics import (
    compute_evaluation_metrics,
    compute_history_stage_metrics,
)
from phenostress.modeling.splitter import assign_chronological_splits
from phenostress.version import MODEL_ENGINE_VERSION, SOFTWARE_VERSION

ALL_REFERENCE_MODELS: tuple[str, ...] = (
    "persistence",
    "rolling_mean_7d",
    "population_ridge",
    "random_forest",
    "full_personal_offset",
    "fixed_personal_weight",
    "adaptive_gate_reference",
)

OPTIONAL_MODELS: tuple[str, ...] = ("catboost",)


def _make_prediction_frame(
    base_df: pd.DataFrame,
    run_id: str,
    fold_id: str,
    model_id: str,
    predicted_value: np.ndarray,
    population_prediction: np.ndarray,
    personal_delta: np.ndarray,
    personal_weight: np.ndarray,
    past_errors_count: np.ndarray,
    history_stage: np.ndarray,
    scenario: str,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "run_id": run_id,
            "fold_id": fold_id,
            "model_id": model_id,
            "participant_id": base_df["participant_id"].astype("string"),
            "origin_date": base_df["origin_date"].astype("string"),
            "cutoff_at": base_df["cutoff_at"].astype("string"),
            "target_date": base_df["target_date"].astype("string"),
            "split": base_df["split"].astype("string"),
            "known_participant": base_df["known_participant"].astype(bool),
            "history_stage": pd.Series(history_stage, dtype="string"),
            "observed_target": base_df["observed_target"].to_numpy(dtype=float),
            "predicted_value": predicted_value.astype(float),
            "population_prediction": population_prediction.astype(float),
            "personal_delta": personal_delta.astype(float),
            "personal_weight": personal_weight.astype(float),
            "past_errors_count": past_errors_count.astype(int),
            "quality_coverage": base_df["quality_coverage"].to_numpy(dtype=float),
        }
    )

    is_inactive_split = ~out["split"].isin(["train", "validation", "test"])
    missing_target = out["observed_target"].isna()
    missing_pred = out["predicted_value"].isna() | ~np.isfinite(out["predicted_value"])
    unknown_p = ~out["known_participant"]

    invalid_reason = np.full(len(out), "", dtype=object)
    invalid_reason = np.where(is_inactive_split, base_df["purge_reason"].to_numpy(), invalid_reason)
    if scenario == "known_participant_future":
        invalid_reason = np.where(
            (invalid_reason == "") & unknown_p, "unknown_participant", invalid_reason
        )
    invalid_reason = np.where(
        (invalid_reason == "") & missing_target, "missing_target", invalid_reason
    )
    invalid_reason = np.where(
        (invalid_reason == "") & missing_pred, "missing_predictor", invalid_reason
    )

    score_eligible = (~is_inactive_split) & (~missing_target) & (~missing_pred)
    out["score_eligible"] = score_eligible.astype(bool)
    out["invalid_reason"] = pd.Series(invalid_reason, dtype="string")
    return out


def _execute_single_fold(
    df_base: pd.DataFrame,
    fold_spec: EvaluationFoldSpec,
    feature_cols: list[str],
    requested_models: list[str],
    cfg: StudyConfig,
    run_id: str,
    config_hash: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], list[str]]:
    """
    Execute the exact Section 10 reference pipeline & Section 12 baselines on a single fold
    with strict isolation between train, validation, and test, followed by optional leak-free SHAP.
    """
    fold_warnings: list[str] = []
    df = df_base.copy()
    df["split"] = fold_spec.split_series.to_numpy()
    df["purge_reason"] = fold_spec.purge_reason_series.to_numpy()
    df["known_participant"] = fold_spec.known_participant_series.to_numpy()

    train_eligible_mask = (df["split"] == "train") & df["observed_target"].notna()
    train_df = df.loc[train_eligible_mask].copy()
    X_all = df[feature_cols].to_numpy(dtype=float)

    # 1. Population Ridge fitted ONLY on eligible train rows
    pop_ridge = fit_population_ridge(
        train_df=train_df,
        feature_columns=feature_cols,
        ridge_alpha=cfg.hybrid.ridge_alpha,
    )
    pop_pred_all = pop_ridge.predict(X_all).astype(float)

    # 2. Strictly out-of-sample past predictions for personal residual history
    oos_train_preds = compute_expanding_oos_train_predictions(
        df=df,
        feature_columns=feature_cols,
        ridge_alpha=cfg.hybrid.ridge_alpha,
    )
    oos_pop_preds = np.where((df["split"] == "train").to_numpy(), oos_train_preds, pop_pred_all)

    personal_delta_all, past_errors_all = compute_personal_residual_history(
        df=df,
        oos_population_preds=oos_pop_preds,
        hybrid_config=cfg.hybrid,
    )
    history_stage_all = classify_history_stage(
        past_errors_count=past_errors_all,
        min_personal_errors=cfg.hybrid.min_personal_errors,
    )

    # 3. Fit fixed weight & adaptive sigmoid gate ONLY on development validation rows
    gate_X_all = build_gate_input_matrix(
        history_days=df["feature_history_days"].to_numpy(dtype=float),
        quality_coverage=df["quality_coverage"].to_numpy(dtype=float),
        past_errors_count=past_errors_all,
    )

    val_fit_mask = (
        (df["split"] == "validation")
        & df["observed_target"].notna()
        & df["known_participant"]
    )
    val_fit_np = val_fit_mask.to_numpy()
    val_fit_df = df.loc[val_fit_mask]

    best_fixed_weight, fixed_val_loss = fit_fixed_personal_weight(
        val_df=val_fit_df,
        pop_pred_val=pop_pred_all[val_fit_np],
        personal_delta_val=personal_delta_all[val_fit_np],
        past_errors_val=past_errors_all[val_fit_np],
        min_personal_errors=cfg.hybrid.min_personal_errors,
    )

    gate_res = fit_adaptive_sigmoid_gate(
        val_df=val_fit_df,
        gate_X_val=gate_X_all[val_fit_np],
        pop_pred_val=pop_pred_all[val_fit_np],
        personal_delta_val=personal_delta_all[val_fit_np],
        past_errors_val=past_errors_all[val_fit_np],
        hybrid_config=cfg.hybrid,
    )
    if gate_res.fallback_used:
        fold_warnings.append(f"[{fold_spec.fold_id}] {gate_res.message}")

    # 4. Random Forest baseline
    rf_model = None
    rf_pred_all: np.ndarray | None = None
    if "random_forest" in requested_models:
        rf_model = fit_random_forest_baseline(
            train_df=train_df,
            feature_columns=feature_cols,
            hybrid_config=cfg.hybrid,
            seed=cfg.seed,
        )
        rf_pred_all = rf_model.predict(X_all).astype(float)

    # 5. Optional CatBoost baseline (only if requested & installed)
    cb_model = None
    cb_pred_all: np.ndarray | None = None
    if "catboost" in requested_models and is_catboost_available():
        cb_model = fit_catboost_baseline(
            train_df=train_df,
            feature_columns=feature_cols,
            hybrid_config=cfg.hybrid,
            seed=cfg.seed,
        )
        cb_pred_all = cb_model.predict(X_all).astype(float)

    # 6. Assemble predictions
    zeros_arr = np.zeros(len(df), dtype=float)
    nan_arr = np.full(len(df), np.nan, dtype=float)
    active_personal = (past_errors_all >= cfg.hybrid.min_personal_errors).astype(float)
    adaptive_pred_all: np.ndarray | None = None

    frames: list[pd.DataFrame] = []

    if "persistence" in requested_models:
        frames.append(
            _make_prediction_frame(
                df, run_id, fold_spec.fold_id, "persistence",
                predict_persistence(df), nan_arr, zeros_arr, zeros_arr,
                past_errors_all, history_stage_all, fold_spec.scenario,
            )
        )
    if "rolling_mean_7d" in requested_models:
        frames.append(
            _make_prediction_frame(
                df, run_id, fold_spec.fold_id, "rolling_mean_7d",
                predict_rolling_mean_7d(df), nan_arr, zeros_arr, zeros_arr,
                past_errors_all, history_stage_all, fold_spec.scenario,
            )
        )
    if "population_ridge" in requested_models:
        frames.append(
            _make_prediction_frame(
                df, run_id, fold_spec.fold_id, "population_ridge",
                pop_pred_all, pop_pred_all, zeros_arr, zeros_arr,
                past_errors_all, history_stage_all, fold_spec.scenario,
            )
        )
    if "random_forest" in requested_models and rf_pred_all is not None:
        frames.append(
            _make_prediction_frame(
                df, run_id, fold_spec.fold_id, "random_forest",
                rf_pred_all, nan_arr, zeros_arr, zeros_arr,
                past_errors_all, history_stage_all, fold_spec.scenario,
            )
        )
    if "catboost" in requested_models and cb_pred_all is not None:
        frames.append(
            _make_prediction_frame(
                df, run_id, fold_spec.fold_id, "catboost",
                cb_pred_all, nan_arr, zeros_arr, zeros_arr,
                past_errors_all, history_stage_all, fold_spec.scenario,
            )
        )
    if "full_personal_offset" in requested_models:
        full_w = active_personal.copy()
        frames.append(
            _make_prediction_frame(
                df, run_id, fold_spec.fold_id, "full_personal_offset",
                pop_pred_all + full_w * personal_delta_all, pop_pred_all,
                personal_delta_all, full_w, past_errors_all, history_stage_all, fold_spec.scenario,
            )
        )
    if "fixed_personal_weight" in requested_models:
        fixed_w = best_fixed_weight * active_personal
        frames.append(
            _make_prediction_frame(
                df, run_id, fold_spec.fold_id, "fixed_personal_weight",
                pop_pred_all + fixed_w * personal_delta_all, pop_pred_all,
                personal_delta_all, fixed_w, past_errors_all, history_stage_all, fold_spec.scenario,
            )
        )
    if "adaptive_gate_reference" in requested_models:
        adaptive_w = apply_adaptive_gate(
            gate_X=gate_X_all,
            beta=gate_res.beta,
            past_errors_count=past_errors_all,
            min_personal_errors=cfg.hybrid.min_personal_errors,
            fallback_zero=gate_res.fallback_used,
        )
        adaptive_pred_all = pop_pred_all + adaptive_w * personal_delta_all
        frames.append(
            _make_prediction_frame(
                df, run_id, fold_spec.fold_id, "adaptive_gate_reference",
                adaptive_pred_all, pop_pred_all,
                personal_delta_all, adaptive_w, past_errors_all, history_stage_all, fold_spec.scenario,
            )
        )

    fold_preds = pd.concat(frames, ignore_index=True)

    # 7. Phase 4 SHAP Explainability (strictly leak-free: train background, test evaluation)
    fold_shap = pd.DataFrame()
    shap_meta: dict[str, Any] = {"enabled": False}
    if cfg.evaluation.enable_shap:
        if fold_spec.scenario == "unseen_participant":
            test_eval_mask = (df["split"] == "test") & (~df["known_participant"])
        else:
            test_eval_mask = (df["split"] == "test") & df["known_participant"]

        fold_shap, shap_meta = compute_fold_shap_explanations(
            df=df,
            train_mask=train_eligible_mask.to_numpy(),
            eval_mask=test_eval_mask.to_numpy(),
            feature_cols=feature_cols,
            requested_models=requested_models,
            pop_ridge=pop_ridge,
            rf_model=rf_model,
            cb_model=cb_model,
            gate_res=gate_res,
            pop_pred_all=pop_pred_all,
            rf_pred_all=rf_pred_all,
            cb_pred_all=cb_pred_all,
            adaptive_pred_all=adaptive_pred_all,
            personal_delta_all=personal_delta_all,
            past_errors_all=past_errors_all,
            cfg=cfg,
            run_id=run_id,
            fold_id=fold_spec.fold_id,
            config_hash=config_hash,
        )
        shap_meta["enabled"] = True

    fold_splits = pd.DataFrame(
        {
            "fold_id": fold_spec.fold_id,
            "scenario": fold_spec.scenario,
            "split_mode": fold_spec.split_mode,
            "participant_id": df["participant_id"].astype("string"),
            "origin_date": df["origin_date"].astype("string"),
            "target_date": df["target_date"].astype("string"),
            "split": df["split"].astype("string"),
            "purge_reason": df["purge_reason"].astype("string"),
            "known_participant": df["known_participant"].astype(bool),
            "history_stage": pd.Series(history_stage_all, dtype="string"),
        }
    )

    fold_meta: dict[str, Any] = {
        "fold_id": fold_spec.fold_id,
        "scenario": fold_spec.scenario,
        "split_mode": fold_spec.split_mode,
        "train_start_date": fold_spec.train_start_date,
        "val_start_date": fold_spec.val_start_date,
        "test_start_date": fold_spec.test_start_date,
        "test_end_date": fold_spec.test_end_date,
        "n_purged_train_val": fold_spec.n_purged_train_val,
        "n_purged_val_test": fold_spec.n_purged_val_test,
        "n_train_eligible": fold_spec.n_train_eligible,
        "n_val_eligible": fold_spec.n_val_eligible,
        "n_test_eligible": fold_spec.n_test_eligible,
        "held_out_participants": list(fold_spec.held_out_participants),
        "shap_summary": shap_meta,
        "fitted_parameters": {
            "ridge_alpha": cfg.hybrid.ridge_alpha,
            "ridge_intercept": float(pop_ridge.named_steps["regressor"].intercept_),
            "fixed_personal_weight": best_fixed_weight,
            "fixed_personal_val_loss": fixed_val_loss,
            "adaptive_gate_beta": [float(v) for v in gate_res.beta],
            "adaptive_gate_success": gate_res.success,
            "adaptive_gate_fallback_used": gate_res.fallback_used,
            "adaptive_gate_val_loss": (
                None if np.isnan(gate_res.val_loss) else float(gate_res.val_loss)
            ),
            "adaptive_gate_message": gate_res.message,
        },
    }
    return fold_preds, fold_splits, fold_shap, fold_meta, fold_warnings


def run_experiment(
    feature_set: FeatureSet,
    experiment_config: ExperimentConfig,
    progress_callback: Callable[[str, str], None] | None = None,
) -> ExperimentResult:
    """
    Core contract: run_experiment(feature_set, experiment_config) -> ExperimentResult.
    Preserves all Phase 1/2/3 modeling & evaluation behavior intact and adds Phase 4 SHAP outputs.
    """
    t0 = time.perf_counter()
    cfg = experiment_config.study_config
    run_id = experiment_config.run_id or (
        f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    )

    cfg_errors, cfg_warnings = validate_study_config(cfg)
    warnings: list[str] = list(feature_set.warnings) + list(cfg_warnings)
    errors: list[str] = list(cfg_errors)

    if feature_set.status == "error" or feature_set.table is None or feature_set.table.empty:
        errors.append("مجموعهٔ ویژگی معتبر نیست یا خالی است؛ اجرای آزمایش متوقف شد.")

    if errors:
        return ExperimentResult(
            status="error",
            run_id=run_id,
            data_mode=cfg.data_mode,
            warnings=warnings,
            errors=errors,
        )

    def _emit(stage: str, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(stage, msg)

    df = feature_set.table.copy()
    feature_cols = list(feature_set.feature_columns)
    config_hash = compute_config_hash(cfg)

    if experiment_config.include_models is not None:
        requested_models = list(experiment_config.include_models)
    else:
        requested_models = list(ALL_REFERENCE_MODELS)
        if cfg.evaluation.include_optional_models:
            requested_models.append("catboost")

    catboost_installed = is_catboost_available()
    optional_models_status: dict[str, Any] = {
        "catboost": {
            "requested": "catboost" in requested_models,
            "installed": catboost_installed,
            "executed": ("catboost" in requested_models) and catboost_installed,
        }
    }
    if "catboost" in requested_models and not catboost_installed:
        warnings.append(
            "مدل اختیاری CatBoost درخواست شده اما بستهٔ 'catboost' در محیط نصب نیست؛ "
            "این مدل بدون تولید خروجی جعلی رد شد."
        )

    _emit("split", f"ساخت برش‌های ارزیابی ({cfg.evaluation.scenario} / {cfg.evaluation.split})...")
    folds: list[EvaluationFoldSpec] = []
    split_errors: list[str] = []
    total_calendar_days = int(
        (
            pd.to_datetime(df["origin_date"]).max() - pd.to_datetime(df["origin_date"]).min()
        ).days
    ) + 1

    if cfg.evaluation.scenario == "unseen_participant":
        folds, split_errors = generate_unseen_participant_folds(
            df=df, eval_config=cfg.evaluation, seed=cfg.seed
        )
    elif cfg.evaluation.split in ("expanding_forward", "rolling_forward"):
        folds, split_errors = generate_forward_temporal_folds(
            df=df, eval_config=cfg.evaluation
        )
    else:
        split_info, split_errors = assign_chronological_splits(df, cfg.evaluation)
        if not split_errors and split_info is not None:
            train_mask = (split_info.split_series == "train") & df["observed_target"].notna()
            train_pids = set(df.loc[train_mask, "participant_id"].astype(str).unique())
            known_p = df["participant_id"].astype(str).isin(train_pids)
            n_unknown_test = int(((split_info.split_series == "test") & (~known_p)).sum())
            if n_unknown_test > 0:
                warnings.append(
                    f"تعداد {n_unknown_test} سطر در بخش آزمون متعلق به افراد دیده‌نشده در آموزش است و طبق قرارداد از معیار known_participant=True جدا نگه داشته می‌شود."
                )
            folds = [
                EvaluationFoldSpec(
                    fold_id="fold_0",
                    scenario="known_participant_future",
                    split_mode="chronological",
                    split_series=split_info.split_series,
                    purge_reason_series=split_info.purge_reason_series,
                    known_participant_series=known_p,
                    train_start_date=split_info.train_start_date,
                    val_start_date=split_info.val_start_date,
                    test_start_date=split_info.test_start_date,
                    test_end_date=split_info.last_origin_date,
                    n_purged_train_val=split_info.n_purged_train_val,
                    n_purged_val_test=split_info.n_purged_val_test,
                    n_train_eligible=split_info.n_train_eligible,
                    n_val_eligible=split_info.n_val_eligible,
                    n_test_eligible=split_info.n_test_eligible,
                )
            ]

    if split_errors or not folds:
        return ExperimentResult(
            status="error",
            run_id=run_id,
            data_mode=cfg.data_mode,
            warnings=warnings,
            errors=errors + split_errors,
        )

    all_pred_frames: list[pd.DataFrame] = []
    all_split_frames: list[pd.DataFrame] = []
    all_shap_frames: list[pd.DataFrame] = []
    fold_metadata_list: list[dict[str, Any]] = []

    for idx_f, fold_spec in enumerate(folds):
        _emit(
            f"fold_{idx_f + 1}",
            f"اجرای مدل‌ها و محاسبهٔ SHAP روی برش {fold_spec.fold_id} ({idx_f + 1}/{len(folds)})...",
        )
        f_preds, f_splits, f_shap, f_meta, f_warns = _execute_single_fold(
            df_base=df,
            fold_spec=fold_spec,
            feature_cols=feature_cols,
            requested_models=requested_models,
            cfg=cfg,
            run_id=run_id,
            config_hash=config_hash,
        )
        all_pred_frames.append(f_preds)
        all_split_frames.append(f_splits)
        if not f_shap.empty:
            all_shap_frames.append(f_shap)
        fold_metadata_list.append(f_meta)
        warnings.extend(f_warns)

    predictions_df = pd.concat(all_pred_frames, ignore_index=True)
    split_assignments_df = pd.concat(all_split_frames, ignore_index=True)
    shap_df = pd.concat(all_shap_frames, ignore_index=True) if all_shap_frames else pd.DataFrame()
    feature_importance_df = (
        summarize_feature_importance(shap_df, data_mode=cfg.data_mode)
        if not shap_df.empty
        else pd.DataFrame()
    )

    _emit("metrics", "محاسبهٔ معیارهای ارزیابی، تفکیک سابقه و مقایسهٔ زوجی خوشه‌ای...")
    metrics_df, per_person_df = compute_evaluation_metrics(
        predictions_df=predictions_df,
        data_mode=cfg.data_mode,
        scenario=cfg.evaluation.scenario,
    )
    history_stage_df = compute_history_stage_metrics(
        predictions_df=predictions_df,
        data_mode=cfg.data_mode,
        scenario=cfg.evaluation.scenario,
    )
    pairwise_df = compute_pairwise_cluster_bootstrap(
        predictions_df=predictions_df,
        baseline_model_id=cfg.evaluation.comparison_baseline_model,
        split="test",
        scenario=cfg.evaluation.scenario,
        n_bootstrap=cfg.evaluation.bootstrap_iterations,
        seed=cfg.seed,
        data_mode=cfg.data_mode,
    )

    elapsed_sec = round(time.perf_counter() - t0, 4)
    evaluation_mode_label = (
        "ارزیابی با کنترل زمان وصول (received_at)"
        if feature_set.has_received_at
        else "ارزیابی گذشته‌نگر بر اساس زمان مشاهده"
    )

    first_fold = fold_metadata_list[0]
    executed_models = list(dict.fromkeys(predictions_df["model_id"].astype(str).tolist()))

    run_metadata: dict[str, Any] = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "software_version": SOFTWARE_VERSION,
        "model_engine_version": MODEL_ENGINE_VERSION,
        "feature_engine_version": feature_set.feature_engine_version,
        "adapter_name": feature_set.adapter_name,
        "adapter_version": feature_set.adapter_version,
        "data_mode": cfg.data_mode,
        "data_mode_fa": "مصنوعی" if cfg.data_mode == "synthetic" else "واقعی",
        "evaluation_mode": evaluation_mode_label,
        "evaluation_scenario": cfg.evaluation.scenario,
        "evaluation_split_mode": cfg.evaluation.split,
        "n_folds": len(folds),
        "has_received_at": feature_set.has_received_at,
        "config": cfg.to_dict(),
        "config_hash": config_hash,
        "source_hashes": feature_set.source_hashes,
        "feature_columns": feature_cols,
        "models_executed": executed_models,
        "optional_models_status": optional_models_status,
        "explainability": {
            "enabled": bool(cfg.evaluation.enable_shap),
            "background_split": "train",
            "n_shap_rows": int(len(shap_df)),
            "explained_models": (
                list(dict.fromkeys(shap_df["model_id"].astype(str).tolist()))
                if not shap_df.empty
                else []
            ),
            "methods_by_model": first_fold.get("shap_summary", {}).get("methods_used", {}),
        },
        "split_summary": {
            "train_start_date": first_fold["train_start_date"],
            "val_start_date": first_fold["val_start_date"],
            "test_start_date": first_fold["test_start_date"],
            "last_origin_date": fold_metadata_list[-1]["test_end_date"],
            "total_calendar_days": total_calendar_days,
            "n_folds": len(folds),
            "n_purged_train_val": int(sum(f["n_purged_train_val"] for f in fold_metadata_list)),
            "n_purged_val_test": int(sum(f["n_purged_val_test"] for f in fold_metadata_list)),
            "n_train_eligible": int(sum(f["n_train_eligible"] for f in fold_metadata_list)),
            "n_val_eligible": int(sum(f["n_val_eligible"] for f in fold_metadata_list)),
            "n_test_eligible": int(sum(f["n_test_eligible"] for f in fold_metadata_list)),
        },
        "fitted_parameters": first_fold["fitted_parameters"],
        "folds": fold_metadata_list,
        "runtime_seconds": elapsed_sec,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scipy_version": scipy.__version__,
            "sklearn_version": sklearn.__version__,
        },
        "warnings": warnings,
        "errors": [],
    }

    _emit("completed", "اجرای آزمایش با موفقیت به پایان رسید.")
    status = "warning" if warnings else "ok"
    return ExperimentResult(
        status=status,
        warnings=warnings,
        errors=[],
        run_id=run_id,
        data_mode=cfg.data_mode,
        model_engine_version=MODEL_ENGINE_VERSION,
        metrics=metrics_df,
        per_person_metrics=per_person_df,
        predictions=predictions_df,
        split_assignments=split_assignments_df,
        pairwise_comparisons=pairwise_df,
        history_stage_metrics=history_stage_df,
        shap_values=shap_df,
        feature_importance=feature_importance_df,
        run_metadata=run_metadata,
    )
