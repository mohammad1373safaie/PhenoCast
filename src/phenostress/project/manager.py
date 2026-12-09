from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from phenostress.contracts.config import load_study_config, save_study_config
from phenostress.contracts.models import DataMode, StudyConfig
from phenostress.project.dictionary import (
    DataDictionary,
    build_default_data_dictionary,
    load_data_dictionary,
    save_data_dictionary,
)
from phenostress.version import SCHEMA_VERSION, SOFTWARE_VERSION

DEFAULT_OPEN_RESEARCH_DECISIONS: dict[str, str] = {
    "instrument_id": "TO_BE_DEFINED",
    "instrument_version": "TO_BE_DEFINED",
    "ema_frequency_and_timing": "TO_BE_DEFINED",
    "daily_aggregation_rule": "TO_BE_DEFINED",
    "prediction_cutoff_policy": "TO_BE_DEFINED",
    "data_delivery_pathway": "TO_BE_DEFINED",
    "sensor_quality_definition": "TO_BE_DEFINED",
    "allowed_features_policy": "TO_BE_DEFINED",
    "minimum_important_change": "TO_BE_DEFINED",
    "deterioration_event_definition": "TO_BE_DEFINED",
    "sample_size_and_followup_justification": "TO_BE_DEFINED",
}


@dataclass
class ProjectSpec:
    """
    Persistent local project metadata (project.json, Sections 5, 16, 19, 22).
    Tracks construct identity, unresolved research decisions, and active dataset/run hashes
    so changing the input dataset immediately invalidates prior results (UI01).
    """

    project_schema_version: str = SCHEMA_VERSION
    software_version: str = SOFTWARE_VERSION
    project_id: str = ""
    project_name: str = ""
    study_id: str = "demo_study"
    data_mode: DataMode = "synthetic"
    construct_type: str = "academic_stress_daily"
    construct_label_fa: str = "استرس تحصیلی روزانه"
    protocol_version: str = "0.1-draft"
    created_at_utc: str = ""
    updated_at_utc: str = ""
    open_research_decisions: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_OPEN_RESEARCH_DECISIONS)
    )
    active_dataset_id: str | None = None
    active_dataset_hash: str | None = None
    active_dataset_sources: list[str] = field(default_factory=list)
    active_dataset_construct: str | None = None
    last_quality_report_path: str | None = None
    last_run_id: str | None = None
    last_run_dataset_hash: str | None = None
    last_run_status: str | None = None
    last_run_artifact_dir: str | None = None

    def unresolved_decisions(self) -> list[str]:
        return [
            key
            for key, value in self.open_research_decisions.items()
            if str(value).strip().upper() == "TO_BE_DEFINED"
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ProjectSpec:
        decisions = dict(DEFAULT_OPEN_RESEARCH_DECISIONS)
        decisions.update(raw.get("open_research_decisions", {}))
        return cls(
            project_schema_version=str(raw.get("project_schema_version", SCHEMA_VERSION)),
            software_version=str(raw.get("software_version", SOFTWARE_VERSION)),
            project_id=str(raw.get("project_id", "")),
            project_name=str(raw.get("project_name", "")),
            study_id=str(raw.get("study_id", "demo_study")),
            data_mode=raw.get("data_mode", "synthetic"),
            construct_type=str(raw.get("construct_type", "academic_stress_daily")),
            construct_label_fa=str(raw.get("construct_label_fa", "استرس تحصیلی روزانه")),
            protocol_version=str(raw.get("protocol_version", "0.1-draft")),
            created_at_utc=str(raw.get("created_at_utc", "")),
            updated_at_utc=str(raw.get("updated_at_utc", "")),
            open_research_decisions=decisions,
            active_dataset_id=raw.get("active_dataset_id"),
            active_dataset_hash=raw.get("active_dataset_hash"),
            active_dataset_sources=list(raw.get("active_dataset_sources", [])),
            active_dataset_construct=raw.get("active_dataset_construct"),
            last_quality_report_path=raw.get("last_quality_report_path"),
            last_run_id=raw.get("last_run_id"),
            last_run_dataset_hash=raw.get("last_run_dataset_hash"),
            last_run_status=raw.get("last_run_status"),
            last_run_artifact_dir=raw.get("last_run_artifact_dir"),
        )


@dataclass(frozen=True)
class ProjectStateReport:
    project_id: str
    data_mode: DataMode
    construct_type: str
    has_active_dataset: bool
    has_previous_run: bool
    is_result_stale: bool
    stale_reason_fa: str
    active_dataset_hash: str | None
    last_run_id: str | None
    last_run_dataset_hash: str | None
    unresolved_research_decisions: list[str]


def compute_combined_dataset_hash(source_hashes: dict[str, str]) -> str:
    payload = json.dumps(source_hashes, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ProjectManager:
    """
    Manages a standalone local PhenoStress project folder separated from application binaries:
      <project_dir>/
        ├── project.json
        ├── study_config.json
        ├── feature_dictionary.json
        ├── quality_report.json
        └── runs/
    """

    def __init__(self, project_dir: str | Path) -> None:
        self.project_dir = Path(project_dir)
        self.project_json_path = self.project_dir / "project.json"
        self.study_config_path = self.project_dir / "study_config.json"
        self.dictionary_path = self.project_dir / "feature_dictionary.json"
        self.quality_report_path = self.project_dir / "quality_report.json"
        self.runs_dir = self.project_dir / "runs"

    @classmethod
    def create_project(
        cls,
        project_dir: str | Path,
        project_name: str,
        study_id: str,
        construct_type: str = "academic_stress_daily",
        construct_label_fa: str = "استرس تحصیلی روزانه",
        data_mode: DataMode = "synthetic",
        study_config: StudyConfig | None = None,
        data_dictionary: DataDictionary | None = None,
        open_research_decisions: dict[str, str] | None = None,
    ) -> tuple[ProjectManager, ProjectSpec]:
        manager = cls(project_dir)
        if manager.project_json_path.exists():
            raise FileExistsError(
                f"در مسیر '{manager.project_dir}' از قبل پروندهٔ پروژه (project.json) وجود دارد."
            )

        manager.project_dir.mkdir(parents=True, exist_ok=True)
        manager.runs_dir.mkdir(parents=True, exist_ok=True)

        now = datetime.now(timezone.utc).isoformat()
        cfg = study_config or StudyConfig(study_id=study_id, data_mode=data_mode)
        cfg.study_id = study_id
        cfg.data_mode = data_mode
        cfg.target.construct = construct_type

        decisions = dict(DEFAULT_OPEN_RESEARCH_DECISIONS)
        decisions["instrument_id"] = cfg.target.instrument_id
        if open_research_decisions:
            decisions.update(open_research_decisions)

        spec = ProjectSpec(
            project_id=f"proj_{uuid.uuid4().hex[:10]}",
            project_name=project_name.strip() or study_id,
            study_id=study_id,
            data_mode=data_mode,
            construct_type=construct_type,
            construct_label_fa=construct_label_fa,
            created_at_utc=now,
            updated_at_utc=now,
            open_research_decisions=decisions,
        )

        dictionary = data_dictionary or build_default_data_dictionary(
            construct_type=construct_type,
            construct_label_fa=construct_label_fa,
            scale_min=cfg.target.scale_min,
            scale_max=cfg.target.scale_max,
            instrument_id=cfg.target.instrument_id,
            prediction_cutoff=cfg.target.prediction_cutoff,
        )

        manager.save_spec(spec)
        save_study_config(cfg, manager.study_config_path)
        save_data_dictionary(dictionary, manager.dictionary_path)
        return manager, spec

    def load_spec(self) -> ProjectSpec:
        if not self.project_json_path.exists():
            raise FileNotFoundError(
                f"فایل پروندهٔ پروژه در مسیر '{self.project_json_path}' یافت نشد."
            )
        with self.project_json_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return ProjectSpec.from_dict(raw)

    def save_spec(self, spec: ProjectSpec) -> Path:
        spec.updated_at_utc = datetime.now(timezone.utc).isoformat()
        self.project_dir.mkdir(parents=True, exist_ok=True)
        with self.project_json_path.open("w", encoding="utf-8") as fh:
            json.dump(spec.to_dict(), fh, ensure_ascii=False, indent=2)
        return self.project_json_path

    def load_study_config(self) -> StudyConfig:
        return load_study_config(self.study_config_path)

    def save_study_config(self, config: StudyConfig) -> Path:
        return save_study_config(config, self.study_config_path)

    def load_dictionary(self) -> DataDictionary:
        return load_data_dictionary(self.dictionary_path)

    def save_dictionary(self, dictionary: DataDictionary) -> Path:
        return save_data_dictionary(dictionary, self.dictionary_path)

    def update_open_decision(self, key: str, value: str) -> ProjectSpec:
        spec = self.load_spec()
        spec.open_research_decisions[key] = value
        self.save_spec(spec)
        return spec

    def register_active_dataset(
        self,
        source_paths: list[str],
        source_hashes: dict[str, str],
        dataset_construct: str,
        quality_report_path: str | None = None,
    ) -> tuple[ProjectSpec, bool]:
        """
        Register newly imported dataset on the project.
        Enforces Section 5 construct compatibility and UI01 stale-result detection:
        Returns (updated_spec, dataset_changed).
        """
        spec = self.load_spec()

        # Section 5: Prevent silent mixing of incompatible psychological constructs
        if dataset_construct != spec.construct_type:
            raise ValueError(
                f"ناسازگاری سازهٔ پژوهش: سازهٔ ثبت‌شده در پروژه '{spec.construct_type}' است، "
                f"اما سازهٔ دادهٔ ورودی '{dataset_construct}' اعلام شده است. ادغام بی‌قید دو سازهٔ متفاوت مجاز نیست."
            )

        new_hash = compute_combined_dataset_hash(source_hashes)
        dataset_changed = spec.active_dataset_hash != new_hash

        spec.active_dataset_id = f"ds_{new_hash[:12]}"
        spec.active_dataset_hash = new_hash
        spec.active_dataset_sources = list(source_paths)
        spec.active_dataset_construct = dataset_construct
        if quality_report_path is not None:
            spec.last_quality_report_path = quality_report_path

        self.save_spec(spec)
        return spec, dataset_changed

    def record_completed_run(
        self,
        run_id: str,
        dataset_hash: str,
        status: str,
        artifact_dir: str | None,
    ) -> ProjectSpec:
        spec = self.load_spec()
        spec.last_run_id = run_id
        spec.last_run_dataset_hash = dataset_hash
        spec.last_run_status = status
        spec.last_run_artifact_dir = artifact_dir
        self.save_spec(spec)
        return spec

    def inspect_state(self) -> ProjectStateReport:
        """
        UI01 contract: unambiguously report whether the last run's result belongs to the
        currently active dataset or has been invalidated by a dataset change.
        """
        spec = self.load_spec()
        has_ds = spec.active_dataset_hash is not None
        has_run = spec.last_run_id is not None

        is_stale = False
        reason = ""
        if has_run and has_ds and spec.last_run_dataset_hash != spec.active_dataset_hash:
            is_stale = True
            reason = (
                "دادهٔ ورودی پس از آخرین اجرای تحلیل تغییر کرده است؛ "
                "نتایج اجرای قبلی به دادهٔ جدید نسبت داده نمی‌شوند و اجرای تازه‌ای لازم است."
            )
        elif has_run and spec.last_run_status != "completed":
            is_stale = True
            reason = "آخرین اجرا به صورت کامل به پایان نرسیده است و خروجی معتبر محسوب نمی‌شود."

        return ProjectStateReport(
            project_id=spec.project_id,
            data_mode=spec.data_mode,
            construct_type=spec.construct_type,
            has_active_dataset=has_ds,
            has_previous_run=has_run,
            is_result_stale=is_stale,
            stale_reason_fa=reason,
            active_dataset_hash=spec.active_dataset_hash,
            last_run_id=spec.last_run_id,
            last_run_dataset_hash=spec.last_run_dataset_hash,
            unresolved_research_decisions=spec.unresolved_decisions(),
        )

    def delete_project(self, confirm_project_id: str) -> None:
        """Section 19: Explicit confirmation required before deleting project files."""
        spec = self.load_spec()
        if confirm_project_id != spec.project_id:
            raise ValueError(
                "حذف پروژه نیازمند تأیید صریح شناسهٔ پروژه (confirm_project_id) است؛ عملیات لغو شد."
            )
        shutil.rmtree(self.project_dir)
