from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import pandas as pd

from phenostress.version import (
    ADAPTER_VERSION,
    CONTRACT_VERSION,
    FEATURE_ENGINE_VERSION,
    MODEL_ENGINE_VERSION,
    SCHEMA_VERSION,
    SOFTWARE_VERSION,
)

ServiceStatus = Literal["ok", "warning", "error", "disabled"]
DataMode = Literal["synthetic", "real"]

RESERVED_INTERNAL_FEATURES: tuple[str, ...] = (
    "feature_stress_today",
    "feature_stress_lag1",
    "feature_stress_mean7",
    "feature_history_days",
    "feature_weekday_sin",
    "feature_weekday_cos",
    "feature_coverage",
)


@dataclass
class TargetConfig:
    column: str = "stress"
    construct: str = "academic_stress"
    instrument_id: str = "TO_BE_DEFINED"
    horizon_calendar_days: int = 1
    prediction_cutoff: str = "end_of_local_day"
    scale_min: float | None = 0.0
    scale_max: float | None = 10.0


@dataclass
class EvaluationConfig:
    scenario: str = "known_participant_future"
    split: str = "chronological"
    train_fraction: float = 0.60
    validation_fraction: float = 0.20
    test_fraction: float = 0.20
    primary_metric: str = "participant_macro_mae"
    min_calendar_days: int = 24
    min_train_pairs: int = 20
    min_validation_pairs: int = 8
    min_test_pairs: int = 8
    # Phase 3 multi-fold temporal, unseen-participant & cluster bootstrap settings
    n_temporal_folds: int = 3
    rolling_train_days: int | None = None
    n_participant_folds: int = 3
    bootstrap_iterations: int = 400
    comparison_baseline_model: str = "population_ridge"
    include_optional_models: bool = False
    # Phase 4 SHAP explainability settings
    enable_shap: bool = True
    shap_max_background_samples: int = 100


@dataclass
class HybridConfig:
    variant: str = "reference_residual_bias"
    ridge_alpha: float = 10.0
    history_window_days: int = 28
    min_personal_errors: int = 3
    shrinkage: float = 5.0
    gate_penalty: float = 0.01
    gate_bound: float = 8.0
    rf_n_estimators: int = 80
    rf_max_depth: int = 5
    rf_min_samples_leaf: int = 8
    # Section 12 optional CatBoost reference settings
    catboost_iterations: int = 150
    catboost_depth: int = 4
    catboost_learning_rate: float = 0.05


@dataclass
class StudyConfig:
    schema_version: str = SCHEMA_VERSION
    study_id: str = "demo_study"
    data_mode: DataMode = "synthetic"
    timezone: str = "Asia/Tehran"
    target: TargetConfig = field(default_factory=TargetConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    seed: int = 7

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ColumnMapping:
    participant_id: str = "participant_id"
    date: str = "date"
    stress: str = "stress"
    quality_coverage: str | None = "quality_coverage"
    received_at: str | None = "received_at"
    feature_columns: list[str] | None = None


@dataclass
class CutoffPolicy:
    prediction_cutoff: str = "end_of_local_day"
    cutoff_hour: int = 23
    cutoff_minute: int = 59
    cutoff_second: int = 59
    horizon_calendar_days: int = 1


@dataclass
class FeatureConfig:
    rolling_window_days: int = 7
    include_weekday_cyclical: bool = True
    include_behavioral_features: bool = True


@dataclass
class ExperimentConfig:
    study_config: StudyConfig
    run_id: str | None = None
    include_models: list[str] | None = None


@dataclass
class ExplainConfig:
    method: str = "shap"
    model_id: str = "population_ridge"
    run_dir: str | None = None
    fold_id: str | None = None


@dataclass
class ExportConfig:
    output_dir: str
    include_parquet: bool = True


@dataclass
class DatasetBundle:
    data: pd.DataFrame
    source_paths: list[str]
    source_hashes: dict[str, str]
    data_mode: DataMode
    adapter_name: str
    adapter_version: str = ADAPTER_VERSION
    has_received_at: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ServiceResultBase:
    status: ServiceStatus
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    contract_version: str = CONTRACT_VERSION
    software_version: str = SOFTWARE_VERSION


@dataclass
class ImportResult(ServiceResultBase):
    dataset: DatasetBundle | None = None
    row_count: int = 0
    participant_count: int = 0
    column_report: dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityReport(ServiceResultBase):
    is_valid: bool = False
    summary: dict[str, Any] = field(default_factory=dict)
    per_participant: list[dict[str, Any]] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    data_mode: DataMode = "synthetic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "is_valid": self.is_valid,
            "data_mode": self.data_mode,
            "warnings": self.warnings,
            "errors": self.errors,
            "summary": self.summary,
            "per_participant": self.per_participant,
            "checks": self.checks,
            "contract_version": self.contract_version,
            "software_version": self.software_version,
        }


@dataclass
class FeatureSet(ServiceResultBase):
    table: pd.DataFrame | None = None
    feature_columns: list[str] = field(default_factory=list)
    feature_dictionary: list[dict[str, Any]] = field(default_factory=list)
    feature_engine_version: str = FEATURE_ENGINE_VERSION
    cutoff_policy: CutoffPolicy = field(default_factory=CutoffPolicy)
    data_mode: DataMode = "synthetic"
    has_received_at: bool = False
    source_hashes: dict[str, str] = field(default_factory=dict)
    adapter_name: str = ""
    adapter_version: str = ADAPTER_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResult(ServiceResultBase):
    run_id: str = ""
    data_mode: DataMode = "synthetic"
    model_engine_version: str = MODEL_ENGINE_VERSION
    metrics: pd.DataFrame | None = None
    per_person_metrics: pd.DataFrame | None = None
    predictions: pd.DataFrame | None = None
    split_assignments: pd.DataFrame | None = None
    pairwise_comparisons: pd.DataFrame | None = None
    history_stage_metrics: pd.DataFrame | None = None
    shap_values: pd.DataFrame | None = None
    feature_importance: pd.DataFrame | None = None
    run_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Explanation(ServiceResultBase):
    run_id: str = ""
    prediction_id: str = ""
    model_id: str = ""
    method: str = ""
    values: dict[str, float] | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ArtifactManifest(ServiceResultBase):
    run_id: str = ""
    output_dir: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)
    data_mode: DataMode = "synthetic"
