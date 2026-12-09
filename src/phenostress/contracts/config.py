from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from phenostress.contracts.models import (
    EvaluationConfig,
    HybridConfig,
    StudyConfig,
    TargetConfig,
)
from phenostress.version import SCHEMA_VERSION

SUPPORTED_SCENARIOS = ("known_participant_future", "unseen_participant")
SUPPORTED_SPLITS = ("chronological", "expanding_forward", "rolling_forward")


def _coerce_config(raw: dict[str, Any]) -> StudyConfig:
    target_raw = raw.get("target", {})
    eval_raw = raw.get("evaluation", {})
    hybrid_raw = raw.get("hybrid", {})

    train_f = float(eval_raw.get("train_fraction", 0.60))
    val_f = float(eval_raw.get("validation_fraction", 0.20))
    test_f = float(eval_raw.get("test_fraction", round(1.0 - train_f - val_f, 6)))

    return StudyConfig(
        schema_version=str(raw.get("schema_version", SCHEMA_VERSION)),
        study_id=str(raw.get("study_id", "demo_study")),
        data_mode=raw.get("data_mode", "synthetic"),
        timezone=str(raw.get("timezone", "Asia/Tehran")),
        target=TargetConfig(
            column=str(target_raw.get("column", "stress")),
            construct=str(target_raw.get("construct", "academic_stress")),
            instrument_id=str(target_raw.get("instrument_id", "TO_BE_DEFINED")),
            horizon_calendar_days=int(target_raw.get("horizon_calendar_days", 1)),
            prediction_cutoff=str(target_raw.get("prediction_cutoff", "end_of_local_day")),
            scale_min=(
                None if target_raw.get("scale_min") is None else float(target_raw["scale_min"])
            ),
            scale_max=(
                None if target_raw.get("scale_max") is None else float(target_raw["scale_max"])
            ),
        ),
        evaluation=EvaluationConfig(
            scenario=str(eval_raw.get("scenario", "known_participant_future")),
            split=str(eval_raw.get("split", "chronological")),
            train_fraction=train_f,
            validation_fraction=val_f,
            test_fraction=test_f,
            primary_metric=str(eval_raw.get("primary_metric", "participant_macro_mae")),
            min_calendar_days=int(eval_raw.get("min_calendar_days", 24)),
            min_train_pairs=int(eval_raw.get("min_train_pairs", 20)),
            min_validation_pairs=int(eval_raw.get("min_validation_pairs", 8)),
            min_test_pairs=int(eval_raw.get("min_test_pairs", 8)),
            n_temporal_folds=int(eval_raw.get("n_temporal_folds", 3)),
            rolling_train_days=(
                None
                if eval_raw.get("rolling_train_days") is None
                else int(eval_raw["rolling_train_days"])
            ),
            n_participant_folds=int(eval_raw.get("n_participant_folds", 3)),
            bootstrap_iterations=int(eval_raw.get("bootstrap_iterations", 400)),
            comparison_baseline_model=str(
                eval_raw.get("comparison_baseline_model", "population_ridge")
            ),
            include_optional_models=bool(eval_raw.get("include_optional_models", False)),
            enable_shap=bool(eval_raw.get("enable_shap", True)),
            shap_max_background_samples=int(eval_raw.get("shap_max_background_samples", 100)),
        ),
        hybrid=HybridConfig(
            variant=str(hybrid_raw.get("variant", "reference_residual_bias")),
            ridge_alpha=float(hybrid_raw.get("ridge_alpha", 10.0)),
            history_window_days=int(hybrid_raw.get("history_window_days", 28)),
            min_personal_errors=int(hybrid_raw.get("min_personal_errors", 3)),
            shrinkage=float(hybrid_raw.get("shrinkage", 5.0)),
            gate_penalty=float(hybrid_raw.get("gate_penalty", 0.01)),
            gate_bound=float(hybrid_raw.get("gate_bound", 8.0)),
            rf_n_estimators=int(hybrid_raw.get("rf_n_estimators", 80)),
            rf_max_depth=int(hybrid_raw.get("rf_max_depth", 5)),
            rf_min_samples_leaf=int(hybrid_raw.get("rf_min_samples_leaf", 8)),
            catboost_iterations=int(hybrid_raw.get("catboost_iterations", 150)),
            catboost_depth=int(hybrid_raw.get("catboost_depth", 4)),
            catboost_learning_rate=float(hybrid_raw.get("catboost_learning_rate", 0.05)),
        ),
        seed=int(raw.get("seed", 7)),
    )


def validate_study_config(config: StudyConfig) -> tuple[list[str], list[str]]:
    """Validate study configuration in core. Returns (errors, warnings) in Persian."""
    errors: list[str] = []
    warnings: list[str] = []

    if config.schema_version != SCHEMA_VERSION:
        errors.append(
            f"نسخهٔ طرح تنظیمات ({config.schema_version}) با نسخهٔ پشتیبانی‌شده ({SCHEMA_VERSION}) سازگار نیست."
        )

    if config.data_mode not in ("synthetic", "real"):
        errors.append(
            f"مقدار data_mode نامعتبر است ({config.data_mode})؛ تنها 'synthetic' یا 'real' مجاز است."
        )

    if not config.study_id or not config.study_id.strip():
        errors.append("فیلد study_id نمی‌تواند خالی باشد.")

    if config.target.horizon_calendar_days < 1:
        errors.append("افق پیش‌بینی (horizon_calendar_days) باید حداقل ۱ روز تقویمی باشد.")

    if (
        config.target.scale_min is not None
        and config.target.scale_max is not None
        and config.target.scale_min >= config.target.scale_max
    ):
        errors.append("مقدار scale_min باید اکیداً کوچکتر از scale_max باشد.")

    ev = config.evaluation
    if ev.scenario not in SUPPORTED_SCENARIOS:
        errors.append(
            f"سناریوی ارزیابی '{ev.scenario}' نامعتبر است؛ مقادیر مجاز: {SUPPORTED_SCENARIOS}"
        )
    if ev.split not in SUPPORTED_SPLITS:
        errors.append(
            f"نوع تقسیم زمانی '{ev.split}' نامعتبر است؛ مقادیر مجاز: {SUPPORTED_SPLITS}"
        )

    total_frac = ev.train_fraction + ev.validation_fraction + ev.test_fraction
    if ev.train_fraction <= 0 or ev.validation_fraction <= 0 or ev.test_fraction <= 0:
        errors.append("سهم‌های آموزش، اعتبارسنجی و آزمون باید همگی بزرگتر از صفر باشند.")
    elif abs(total_frac - 1.0) > 1e-6:
        errors.append(
            f"مجموع سهم‌های تقسیم زمانی ({total_frac:.4f}) باید برابر ۱٫۰ باشد."
        )

    if ev.split in ("expanding_forward", "rolling_forward") and ev.n_temporal_folds < 2:
        errors.append("برای ارزیابی چندبرشی رو به جلو، n_temporal_folds باید حداقل ۲ باشد.")
    if ev.rolling_train_days is not None and ev.rolling_train_days < 7:
        errors.append("پنجرهٔ آموزش لغزان (rolling_train_days) باید حداقل ۷ روز باشد.")
    if ev.scenario == "unseen_participant" and ev.n_participant_folds < 2:
        errors.append("برای سناریوی دانشجوی جدید، n_participant_folds باید حداقل ۲ باشد.")
    if ev.bootstrap_iterations < 50:
        errors.append("تعداد تکرار بازنمونه‌گیری خوشه‌ای (bootstrap_iterations) باید حداقل ۵۰ باشد.")
    if ev.shap_max_background_samples < 5:
        errors.append("حداقل تعداد نمونه‌های پس‌زمینهٔ SHAP (shap_max_background_samples) باید ۵ باشد.")

    hb = config.hybrid
    if hb.ridge_alpha < 0:
        errors.append("پارامتر ridge_alpha نمی‌تواند منفی باشد.")
    if hb.history_window_days < 1:
        errors.append("پنجرهٔ تاریخچهٔ خطا (history_window_days) باید حداقل ۱ روز باشد.")
    if hb.min_personal_errors < 1:
        errors.append("حداقل تعداد خطاهای گذشته (min_personal_errors) باید حداقل ۱ باشد.")
    if hb.shrinkage < 0:
        errors.append("پارامتر shrinkage نمی‌تواند منفی باشد.")
    if hb.gate_penalty < 0:
        errors.append("پارامتر gate_penalty نمی‌تواند منفی باشد.")
    if hb.gate_bound <= 0:
        errors.append("کران ضرایب تابع سهم (gate_bound) باید بزرگتر از صفر باشد.")

    if config.data_mode == "real" and config.target.instrument_id == "TO_BE_DEFINED":
        warnings.append(
            "تصمیم باز پژوهشی: فیلد target.instrument_id برای دادهٔ واقعی هنوز 'TO_BE_DEFINED' است و پیش از گزارش تأییدی باید تکمیل شود."
        )
    elif config.data_mode == "synthetic":
        warnings.append(
            "حالت اجرای مصنوعی فعال است (data_mode=synthetic / مصنوعی)؛ نتایج این اجرا صرفاً برای بازتولید فنی و آزمون نرم‌افزار است."
        )

    return errors, warnings


def load_study_config(path: str | Path) -> StudyConfig:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    config = _coerce_config(raw)
    errors, _ = validate_study_config(config)
    if errors:
        raise ValueError(" | ".join(errors))
    return config


def save_study_config(config: StudyConfig, path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(config.to_dict(), fh, ensure_ascii=False, indent=2)
    return out_path


def compute_config_hash(config: StudyConfig) -> str:
    payload = json.dumps(config.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
