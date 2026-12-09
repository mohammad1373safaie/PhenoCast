from __future__ import annotations

import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import QThread, Signal

from phenostress.contracts.models import ColumnMapping, StudyConfig
from phenostress.data.synthetic import (
    SYNTHETIC_PRESETS,
    SyntheticSpec,
    generate_synthetic_dataset,
)
from phenostress.modeling.runner import ALL_REFERENCE_MODELS
from phenostress.project.dictionary import (
    ColumnDictionaryEntry,
    DataDictionary,
    load_data_dictionary,
)
from phenostress.services.experiment_service import ExperimentService


class _RunCancelledError(Exception):
    """Internal exception raised only at safe stage boundaries when cancelled by user."""


@dataclass
class AnalysisJobSpec:
    workspace_dir: str
    study_config: StudyConfig
    use_synthetic: bool = True
    synthetic_scenario: str = "small"
    sensor_csv_path: str = ""
    ema_csv_path: str = ""
    dictionary_path: str = ""
    include_models: list[str] | None = None


def _load_dictionary_flexible(path_str: str) -> DataDictionary:
    """
    Load either a JSON `feature_dictionary.json` or a CSV data dictionary with columns:
    name, definition, unit, score_direction, source, aggregation_rule,
    allowed_min, allowed_max, available_at, required.
    """
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"فایل فرهنگ داده در مسیر '{path}' یافت نشد.")

    if path.suffix.lower() == ".json":
        return load_data_dictionary(path)

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
        if "name" not in df.columns:
            raise ValueError("فایل CSV فرهنگ داده باید حداقل ستون 'name' را داشته باشد.")

        entries: list[ColumnDictionaryEntry] = []
        for _, row in df.iterrows():
            raw_min = row["allowed_min"] if "allowed_min" in df.columns else None
            raw_max = row["allowed_max"] if "allowed_max" in df.columns else None
            allowed_min = (
                None if pd.isna(raw_min) or str(raw_min).strip() == "" else float(raw_min)
            )
            allowed_max = (
                None if pd.isna(raw_max) or str(raw_max).strip() == "" else float(raw_max)
            )
            req_val = row["required"] if "required" in df.columns else False
            required = str(req_val).strip().lower() in ("true", "1", "yes", "بله")

            entries.append(
                ColumnDictionaryEntry(
                    name=str(row["name"]).strip(),
                    definition=(
                        str(row["definition"])
                        if "definition" in df.columns and pd.notna(row["definition"])
                        else ""
                    ),
                    unit=(
                        str(row["unit"])
                        if "unit" in df.columns and pd.notna(row["unit"])
                        else "TO_BE_DEFINED"
                    ),
                    score_direction=(
                        str(row["score_direction"])
                        if "score_direction" in df.columns and pd.notna(row["score_direction"])
                        else "neutral"
                    ),
                    source=(
                        str(row["source"])
                        if "source" in df.columns and pd.notna(row["source"])
                        else "TO_BE_DEFINED"
                    ),
                    aggregation_rule=(
                        str(row["aggregation_rule"])
                        if "aggregation_rule" in df.columns and pd.notna(row["aggregation_rule"])
                        else "TO_BE_DEFINED"
                    ),
                    allowed_min=allowed_min,
                    allowed_max=allowed_max,
                    available_at=(
                        str(row["available_at"])
                        if "available_at" in df.columns and pd.notna(row["available_at"])
                        else "end_of_local_day"
                    ),
                    required=required,
                )
            )

        dictionary = DataDictionary(columns=entries)
        errs = dictionary.validate_entries()
        if errs:
            raise ValueError(" | ".join(errs))
        return dictionary

    raise ValueError(
        f"پسوند فایل فرهنگ داده '{path.suffix}' پشتیبانی نمی‌شود؛ فایل JSON یا CSV انتخاب کنید."
    )


class ExperimentWorker(QThread):
    """
    Background QThread executing ExperimentService off the main GUI thread (UI02 & UI03).
    Emits real stage updates, real-time Persian logs, safe cancellation, and structured results.
    """

    log_message = Signal(str)
    stage_changed = Signal(str, str)
    progress_changed = Signal(int, int)  # (0, 0) => indeterminate busy mode
    finished_success = Signal(object, object, object)  # (ExperimentResult, QualityReport, ArtifactManifest)
    finished_error = Signal(str, str)  # (user_message_fa, technical_details)
    finished_cancelled = Signal(str)

    def __init__(self, job: AnalysisJobSpec, parent: Any = None) -> None:
        super().__init__(parent)
        self.job = job

    def _timestamped(self, text: str) -> str:
        return f"[{datetime.now().strftime('%H:%M:%S')}] {text}"

    def _emit_log(self, text: str) -> None:
        self.log_message.emit(self._timestamped(text))

    def _on_progress(self, stage: str, message: str) -> None:
        if self.isInterruptionRequested():
            raise _RunCancelledError("اجرای تحلیل به درخواست کاربر در مرز امن متوقف شد.")
        self.stage_changed.emit(stage, message)
        self._emit_log(f"({stage}) {message}")
        if stage == "completed":
            self.progress_changed.emit(100, 100)
        else:
            self.progress_changed.emit(0, 0)

    def run(self) -> None:
        try:
            self.progress_changed.emit(0, 0)
            service = ExperimentService(workspace_dir=self.job.workspace_dir)

            if self.isInterruptionRequested():
                raise _RunCancelledError("اجرای تحلیل پیش از شروع لغو شد.")

            if self.job.use_synthetic:
                self._emit_log(
                    f"شروع اجرای آزمایش در حالت دادهٔ «مصنوعی» (سناریو: {self.job.synthetic_scenario})..."
                )
                self.stage_changed.emit("synthetic_init", "تولید دادهٔ مصنوعی و آماده‌سازی...")
                cfg = self.job.study_config
                cfg.data_mode = "synthetic"

                use_default_models = (
                    self.job.include_models is None
                    or set(self.job.include_models) == set(ALL_REFERENCE_MODELS)
                )
                if use_default_models:
                    exp_res, qc, manifest = service.run_synthetic_demo(
                        study_config=cfg,
                        scenario=self.job.synthetic_scenario,
                        progress_callback=self._on_progress,
                    )
                else:
                    preset = SYNTHETIC_PRESETS.get(
                        self.job.synthetic_scenario,
                        SyntheticSpec(scenario_name=self.job.synthetic_scenario, seed=cfg.seed),
                    )
                    spec = SyntheticSpec(
                        scenario_name=preset.scenario_name,
                        n_participants=preset.n_participants,
                        n_days=preset.n_days,
                        start_date=preset.start_date,
                        seed=cfg.seed,
                        missing_stress_rate=preset.missing_stress_rate,
                        missing_coverage_rate=preset.missing_coverage_rate,
                    )
                    bundle = generate_synthetic_dataset(spec)
                    exp_res, qc, manifest = service.execute_pipeline(
                        source=bundle.data,
                        study_config=cfg,
                        include_models=self.job.include_models,
                        progress_callback=self._on_progress,
                    )
            else:
                sensor_p = self.job.sensor_csv_path.strip()
                ema_p = self.job.ema_csv_path.strip()
                dict_p = self.job.dictionary_path.strip()

                if not sensor_p and not ema_p:
                    self.finished_error.emit(
                        "هیچ فایل دادهٔ ورودی انتخاب نشده است. حداقل یک فایل CSV روزانه یا هر دو فایل حسگر و EMA را انتخاب کنید.",
                        "Missing both sensor_csv_path and ema_csv_path.",
                    )
                    return

                data_dict: DataDictionary | None = None
                if dict_p:
                    self._emit_log(f"خواندن فرهنگ داده از: {dict_p}")
                    data_dict = _load_dictionary_flexible(dict_p)

                if sensor_p and ema_p:
                    source: Path | dict[str, Path] = {
                        "ema": Path(ema_p),
                        "sensor": Path(sensor_p),
                    }
                    self._emit_log(
                        f"شروع ورود دو فایل روزانه (اتصال outer join): EMA='{ema_p}' | Sensor='{sensor_p}'"
                    )
                else:
                    single_path = Path(ema_p or sensor_p)
                    source = single_path
                    self._emit_log(f"شروع ورود فایل CSV روزانه: '{single_path}'")

                self.stage_changed.emit("import_qc", "ورود فایل‌ها و کنترل کیفیت داده...")
                exp_res, qc, manifest = service.execute_pipeline(
                    source=source,
                    study_config=self.job.study_config,
                    mapping=ColumnMapping(),
                    data_dictionary=data_dict,
                    include_models=self.job.include_models,
                    progress_callback=self._on_progress,
                )

            if self.isInterruptionRequested():
                raise _RunCancelledError(
                    "اجرای تحلیل توسط کاربر لغو شد؛ خروجی به عنوان کامل‌شده نمایش داده نمی‌شود."
                )

            if exp_res.status == "error":
                err_text = (
                    "\n".join(f"• {e}" for e in exp_res.errors)
                    or "خطای نامشخص در اجرای موتور تحلیل."
                )
                self._emit_log(f"اجرا با خطا متوقف شد:\n{err_text}")
                self.finished_error.emit(err_text, "\n".join(exp_res.errors))
                return

            if exp_res.warnings:
                for w in exp_res.warnings:
                    self._emit_log(f"[هشدار] {w}")

            self.progress_changed.emit(100, 100)
            self._emit_log(f"تحلیل با موفقیت پایان یافت | شناسه اجرا: {exp_res.run_id}")
            if manifest is not None:
                self._emit_log(f"مسیر ذخیرهٔ خروجی‌ها: {manifest.output_dir}")
            self.finished_success.emit(exp_res, qc, manifest)

        except _RunCancelledError as cancel_exc:
            self._emit_log(f"[لغو] {cancel_exc}")
            self.finished_cancelled.emit(str(cancel_exc))
        except Exception as exc:
            tb = traceback.format_exc()
            msg_fa = f"خطای غیرمنتظره در فرایند تحلیل: {exc}"
            self._emit_log(msg_fa)
            self.finished_error.emit(msg_fa, tb)
