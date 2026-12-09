from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from phenostress.contracts.config import compute_config_hash
from phenostress.contracts.models import (
    ArtifactManifest,
    ColumnMapping,
    CutoffPolicy,
    DataMode,
    DatasetBundle,
    ExperimentConfig,
    ExperimentResult,
    ExplainConfig,
    Explanation,
    ExportConfig,
    FeatureConfig,
    FeatureSet,
    ImportResult,
    QualityReport,
    StudyConfig,
)
from phenostress.data.importer import import_dataset
from phenostress.data.synthetic import (
    SYNTHETIC_PRESETS,
    SyntheticSpec,
    generate_synthetic_dataset,
)
from phenostress.data.validator import save_quality_report, validate_dataset
from phenostress.explainability.shap_engine import load_prediction_explanation
from phenostress.features.builder import build_features
from phenostress.modeling.runner import run_experiment
from phenostress.project.dictionary import DataDictionary
from phenostress.project.manager import (
    ProjectManager,
    ProjectSpec,
    ProjectStateReport,
    compute_combined_dataset_hash,
)
from phenostress.reporting.exporter import export_report


def explain_prediction(
    run_id: str,
    prediction_id: str,
    explain_config: ExplainConfig | None = None,
) -> Explanation:
    """
    Core contract: explain_prediction(run_id, prediction_id, explain_config) -> Explanation.
    Loads real computed SHAP values from `shap_values.parquet` when `explain_config.run_dir`
    points to an exported run containing SHAP artifacts. Otherwise returns explicit
    `status='disabled'` and `values=None` (SHAP02: never fabricate explanations).
    """
    ecfg = explain_config or ExplainConfig()
    return load_prediction_explanation(
        run_id=run_id,
        prediction_id=prediction_id,
        explain_config=ecfg,
    )


class RunRegistry:
    """Local SQLite experiment run registry (Section 4.1)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    data_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    artifact_dir TEXT
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def record_run(
        self,
        run_id: str,
        study_id: str,
        data_mode: str,
        status: str,
        config_hash: str,
        artifact_dir: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO runs (run_id, study_id, data_mode, status, config_hash, created_at_utc, updated_at_utc, artifact_dir)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status=excluded.status,
                    updated_at_utc=excluded.updated_at_utc,
                    artifact_dir=COALESCE(excluded.artifact_dir, runs.artifact_dir)
                """,
                (run_id, study_id, data_mode, status, config_hash, now, now, artifact_dir),
            )
            conn.commit()
        finally:
            conn.close()

    def list_runs(self) -> list[dict[str, Any]]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at_utc DESC"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()


class ExperimentService:
    """
    UI-decoupled service facade (Section 4.1 & Section 16).
    Integrates ProjectManager, DataDictionary, QC, Feature Engineering, Modeling, SHAP, and Reporting.
    Contains ZERO GUI imports.
    """

    def __init__(self, workspace_dir: str | Path = "workspace") -> None:
        self.workspace_dir = Path(workspace_dir)
        self.runs_dir = self.workspace_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.registry = RunRegistry(self.workspace_dir / "phenostress_registry.sqlite")

    # --- Phase 2 Project & Data Dictionary Services ---

    def create_project(
        self,
        project_dir: str | Path,
        project_name: str,
        study_id: str,
        construct_type: str = "academic_stress_daily",
        construct_label_fa: str = "استرس تحصیلی روزانه",
        data_mode: DataMode = "synthetic",
        study_config: StudyConfig | None = None,
        data_dictionary: DataDictionary | None = None,
    ) -> tuple[ProjectManager, ProjectSpec]:
        return ProjectManager.create_project(
            project_dir=project_dir,
            project_name=project_name,
            study_id=study_id,
            construct_type=construct_type,
            construct_label_fa=construct_label_fa,
            data_mode=data_mode,
            study_config=study_config,
            data_dictionary=data_dictionary,
        )

    def attach_dataset_to_project(
        self,
        project_dir: str | Path,
        source: str | Path | dict[str, str | Path] | pd.DataFrame,
        mapping: ColumnMapping | None = None,
        construct_type: str | None = None,
        column_units: dict[str, str] | None = None,
    ) -> tuple[ImportResult, QualityReport | None, ProjectStateReport]:
        pm = ProjectManager(project_dir)
        spec = pm.load_spec()
        cfg = pm.load_study_config()
        dictionary = pm.load_dictionary()
        effective_construct = construct_type or spec.construct_type

        imp = self.import_dataset(
            source=source,
            mapping=mapping,
            study_config=cfg,
            construct_type=effective_construct,
            column_units=column_units,
        )
        if imp.status == "error" or imp.dataset is None:
            return imp, None, pm.inspect_state()

        qc = validate_dataset(dataset=imp.dataset, dictionary=dictionary)
        save_quality_report(qc, pm.quality_report_path)

        try:
            pm.register_active_dataset(
                source_paths=imp.dataset.source_paths,
                source_hashes=imp.dataset.source_hashes,
                dataset_construct=effective_construct,
                quality_report_path=str(pm.quality_report_path),
            )
        except ValueError as exc:
            imp.status = "error"
            imp.errors.append(str(exc))
            return imp, qc, pm.inspect_state()

        return imp, qc, pm.inspect_state()

    def run_project_experiment(
        self,
        project_dir: str | Path,
        source: str | Path | dict[str, str | Path] | pd.DataFrame,
        mapping: ColumnMapping | None = None,
        feature_config: FeatureConfig | None = None,
        construct_type: str | None = None,
        column_units: dict[str, str] | None = None,
        run_id: str | None = None,
        include_models: list[str] | None = None,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> tuple[ExperimentResult, QualityReport | None, ArtifactManifest | None, ProjectStateReport]:
        pm = ProjectManager(project_dir)
        spec = pm.load_spec()
        cfg = pm.load_study_config()
        dictionary = pm.load_dictionary()
        effective_construct = construct_type or spec.construct_type

        imp, qc, _ = self.attach_dataset_to_project(
            project_dir=project_dir,
            source=source,
            mapping=mapping,
            construct_type=effective_construct,
            column_units=column_units,
        )
        if imp.status == "error" or imp.dataset is None or qc is None or not qc.is_valid:
            err_res = ExperimentResult(
                status="error",
                data_mode=cfg.data_mode,
                warnings=(imp.warnings + (qc.warnings if qc else [])),
                errors=(imp.errors + (qc.errors if qc else [])),
            )
            return err_res, qc, None, pm.inspect_state()

        fset = self.build_features(
            dataset=imp.dataset,
            study_config=cfg,
            feature_config=feature_config,
            data_dictionary=dictionary,
        )
        if fset.status == "error":
            err_res = ExperimentResult(
                status="error",
                data_mode=cfg.data_mode,
                warnings=imp.warnings + qc.warnings + fset.warnings,
                errors=fset.errors,
            )
            return err_res, qc, None, pm.inspect_state()

        exp_cfg = ExperimentConfig(
            study_config=cfg,
            run_id=run_id,
            include_models=include_models,
        )
        cfg_hash = compute_config_hash(cfg)
        exp_res = run_experiment(
            feature_set=fset,
            experiment_config=exp_cfg,
            progress_callback=progress_callback,
        )
        exp_res.run_metadata["project_id"] = spec.project_id
        exp_res.run_metadata["open_research_decisions"] = dict(spec.open_research_decisions)

        ds_hash = compute_combined_dataset_hash(imp.dataset.source_hashes)
        if exp_res.status == "error":
            self.registry.record_run(
                run_id=exp_res.run_id,
                study_id=cfg.study_id,
                data_mode=cfg.data_mode,
                status="failed",
                config_hash=cfg_hash,
            )
            pm.record_completed_run(
                run_id=exp_res.run_id,
                dataset_hash=ds_hash,
                status="failed",
                artifact_dir=None,
            )
            return exp_res, qc, None, pm.inspect_state()

        manifest = export_report(
            run_id=exp_res.run_id,
            export_config=ExportConfig(output_dir=str(pm.runs_dir)),
            experiment_result=exp_res,
            quality_report=qc,
            feature_set=fset,
        )
        final_status = "completed" if manifest.status != "error" else "failed"
        self.registry.record_run(
            run_id=exp_res.run_id,
            study_id=cfg.study_id,
            data_mode=cfg.data_mode,
            status=final_status,
            config_hash=cfg_hash,
            artifact_dir=manifest.output_dir,
        )
        pm.record_completed_run(
            run_id=exp_res.run_id,
            dataset_hash=ds_hash,
            status=final_status,
            artifact_dir=manifest.output_dir,
        )
        return exp_res, qc, manifest, pm.inspect_state()

    # --- Core Service Contracts ---

    def import_dataset(
        self,
        source: str | Path | dict[str, str | Path] | pd.DataFrame,
        mapping: ColumnMapping | None,
        study_config: StudyConfig,
        construct_type: str | None = None,
        column_units: dict[str, str] | None = None,
    ) -> ImportResult:
        return import_dataset(
            source=source,
            mapping=mapping,
            study_config=study_config,
            construct_type=construct_type,
            column_units=column_units,
        )

    def validate_dataset(
        self,
        dataset: DatasetBundle,
        study_config: StudyConfig,
        data_dictionary: DataDictionary | None = None,
    ) -> QualityReport:
        if data_dictionary is not None:
            return validate_dataset(dataset=dataset, dictionary=data_dictionary)
        dictionary = {
            "scale_min": study_config.target.scale_min,
            "scale_max": study_config.target.scale_max,
        }
        return validate_dataset(dataset=dataset, dictionary=dictionary)

    def build_features(
        self,
        dataset: DatasetBundle,
        study_config: StudyConfig,
        feature_config: FeatureConfig | None = None,
        data_dictionary: DataDictionary | None = None,
    ) -> FeatureSet:
        policy = CutoffPolicy(
            prediction_cutoff=study_config.target.prediction_cutoff,
            horizon_calendar_days=study_config.target.horizon_calendar_days,
        )
        return build_features(
            dataset=dataset,
            feature_config=feature_config or FeatureConfig(),
            cutoff_policy=policy,
            data_dictionary=data_dictionary,
        )

    def explain_prediction(
        self,
        run_id: str,
        prediction_id: str,
        explain_config: ExplainConfig | None = None,
    ) -> Explanation:
        ecfg = explain_config or ExplainConfig()
        if not ecfg.run_dir:
            reg_entry = self.registry.get_run(run_id)
            if reg_entry and reg_entry.get("artifact_dir"):
                ecfg = ExplainConfig(
                    method=ecfg.method,
                    model_id=ecfg.model_id,
                    run_dir=str(reg_entry["artifact_dir"]),
                    fold_id=ecfg.fold_id,
                )
            else:
                candidate_dir = self.runs_dir / run_id
                if candidate_dir.exists():
                    ecfg = ExplainConfig(
                        method=ecfg.method,
                        model_id=ecfg.model_id,
                        run_dir=str(candidate_dir),
                        fold_id=ecfg.fold_id,
                    )
        return explain_prediction(run_id, prediction_id, ecfg)

    def execute_pipeline(
        self,
        source: str | Path | dict[str, str | Path] | pd.DataFrame,
        study_config: StudyConfig,
        mapping: ColumnMapping | None = None,
        feature_config: FeatureConfig | None = None,
        data_dictionary: DataDictionary | None = None,
        run_id: str | None = None,
        include_models: list[str] | None = None,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> tuple[ExperimentResult, QualityReport | None, ArtifactManifest | None]:
        imp = self.import_dataset(source=source, mapping=mapping, study_config=study_config)
        if imp.status == "error" or imp.dataset is None:
            err_res = ExperimentResult(
                status="error",
                data_mode=study_config.data_mode,
                warnings=imp.warnings,
                errors=imp.errors,
            )
            return err_res, None, None

        qc = self.validate_dataset(
            dataset=imp.dataset,
            study_config=study_config,
            data_dictionary=data_dictionary,
        )
        if not qc.is_valid:
            err_res = ExperimentResult(
                status="error",
                data_mode=study_config.data_mode,
                warnings=imp.warnings + qc.warnings,
                errors=qc.errors,
            )
            return err_res, qc, None

        fset = self.build_features(
            dataset=imp.dataset,
            study_config=study_config,
            feature_config=feature_config,
            data_dictionary=data_dictionary,
        )
        if fset.status == "error":
            err_res = ExperimentResult(
                status="error",
                data_mode=study_config.data_mode,
                warnings=imp.warnings + qc.warnings + fset.warnings,
                errors=fset.errors,
            )
            return err_res, qc, None

        exp_cfg = ExperimentConfig(
            study_config=study_config,
            run_id=run_id,
            include_models=include_models,
        )
        cfg_hash = compute_config_hash(study_config)
        exp_res = run_experiment(
            feature_set=fset,
            experiment_config=exp_cfg,
            progress_callback=progress_callback,
        )

        if exp_res.status == "error":
            self.registry.record_run(
                run_id=exp_res.run_id,
                study_id=study_config.study_id,
                data_mode=study_config.data_mode,
                status="failed",
                config_hash=cfg_hash,
            )
            return exp_res, qc, None

        manifest = export_report(
            run_id=exp_res.run_id,
            export_config=ExportConfig(output_dir=str(self.runs_dir)),
            experiment_result=exp_res,
            quality_report=qc,
            feature_set=fset,
        )

        final_status = "completed" if manifest.status != "error" else "failed"
        self.registry.record_run(
            run_id=exp_res.run_id,
            study_id=study_config.study_id,
            data_mode=study_config.data_mode,
            status=final_status,
            config_hash=cfg_hash,
            artifact_dir=manifest.output_dir,
        )
        return exp_res, qc, manifest

    def run_synthetic_demo(
        self,
        study_config: StudyConfig | None = None,
        scenario: str = "small",
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> tuple[ExperimentResult, QualityReport | None, ArtifactManifest | None]:
        cfg = study_config or StudyConfig(data_mode="synthetic")
        cfg.data_mode = "synthetic"
        spec = SYNTHETIC_PRESETS.get(scenario, SyntheticSpec(scenario_name=scenario, seed=cfg.seed))
        spec = SyntheticSpec(
            scenario_name=spec.scenario_name,
            n_participants=spec.n_participants,
            n_days=spec.n_days,
            start_date=spec.start_date,
            seed=cfg.seed,
            missing_stress_rate=spec.missing_stress_rate,
            missing_coverage_rate=spec.missing_coverage_rate,
        )
        bundle = generate_synthetic_dataset(spec)
        return self.execute_pipeline(
            source=bundle.data,
            study_config=cfg,
            progress_callback=progress_callback,
        )
