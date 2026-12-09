from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from phenostress.version import SCHEMA_VERSION

ScoreDirection = Literal[
    "higher_is_worse",
    "higher_is_better",
    "neutral",
    "TO_BE_DEFINED",
]

ColumnRole = Literal[
    "id",
    "date",
    "target",
    "quality",
    "timestamp",
    "feature",
    "derived_feature",
]


@dataclass
class ColumnDictionaryEntry:
    """
    Section 6.2 complete Data Dictionary column contract:
    name, definition, unit, score_direction, source, aggregation_rule,
    allowed range (allowed_min / allowed_max), available_at, and required status.
    """

    name: str
    definition: str
    unit: str = "TO_BE_DEFINED"
    score_direction: ScoreDirection = "neutral"
    source: str = "TO_BE_DEFINED"
    aggregation_rule: str = "TO_BE_DEFINED"
    allowed_min: float | None = None
    allowed_max: float | None = None
    available_at: str = "end_of_local_day"
    required: bool = False
    role: ColumnRole = "feature"
    time_varying: bool = True
    instrument_id: str = "TO_BE_DEFINED"
    instrument_version: str = "TO_BE_DEFINED"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ColumnDictionaryEntry:
        return cls(
            name=str(raw["name"]),
            definition=str(raw.get("definition", "")),
            unit=str(raw.get("unit", "TO_BE_DEFINED")),
            score_direction=raw.get("score_direction", "neutral"),
            source=str(raw.get("source", "TO_BE_DEFINED")),
            aggregation_rule=str(raw.get("aggregation_rule", "TO_BE_DEFINED")),
            allowed_min=(
                None if raw.get("allowed_min") is None else float(raw["allowed_min"])
            ),
            allowed_max=(
                None if raw.get("allowed_max") is None else float(raw["allowed_max"])
            ),
            available_at=str(raw.get("available_at", "end_of_local_day")),
            required=bool(raw.get("required", False)),
            role=raw.get("role", "feature"),
            time_varying=bool(raw.get("time_varying", True)),
            instrument_id=str(raw.get("instrument_id", "TO_BE_DEFINED")),
            instrument_version=str(raw.get("instrument_version", "TO_BE_DEFINED")),
        )


@dataclass
class DataDictionary:
    """Versioned project Data Dictionary (feature_dictionary.json, Section 6.2)."""

    schema_version: str = SCHEMA_VERSION
    construct_type: str = "academic_stress_daily"
    construct_label_fa: str = "استرس تحصیلی روزانه"
    baseline_table_ref: str | None = None
    columns: list[ColumnDictionaryEntry] = field(default_factory=list)

    def get_column(self, name: str) -> ColumnDictionaryEntry | None:
        for entry in self.columns:
            if entry.name == name:
                return entry
        return None

    def upsert_column(self, entry: ColumnDictionaryEntry) -> None:
        for idx, existing in enumerate(self.columns):
            if existing.name == entry.name:
                self.columns[idx] = entry
                return
        self.columns.append(entry)

    def required_column_names(self) -> list[str]:
        return [c.name for c in self.columns if c.required]

    def validate_entries(self) -> list[str]:
        errors: list[str] = []
        seen: set[str] = set()
        for entry in self.columns:
            if not entry.name or not entry.name.strip():
                errors.append("نام ستون در فرهنگ داده نمی‌تواند خالی باشد.")
                continue
            if entry.name in seen:
                errors.append(f"ستون '{entry.name}' بیش از یک بار در فرهنگ داده تعریف شده است.")
            seen.add(entry.name)
            if (
                entry.allowed_min is not None
                and entry.allowed_max is not None
                and entry.allowed_min > entry.allowed_max
            ):
                errors.append(
                    f"در فرهنگ داده برای ستون '{entry.name}'، مقدار allowed_min ({entry.allowed_min}) "
                    f"بزرگتر از allowed_max ({entry.allowed_max}) است."
                )
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "construct_type": self.construct_type,
            "construct_label_fa": self.construct_label_fa,
            "baseline_table_ref": self.baseline_table_ref,
            "columns": [c.to_dict() for c in self.columns],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DataDictionary:
        cols_raw = raw.get("columns", [])
        return cls(
            schema_version=str(raw.get("schema_version", SCHEMA_VERSION)),
            construct_type=str(raw.get("construct_type", "academic_stress_daily")),
            construct_label_fa=str(raw.get("construct_label_fa", "استرس تحصیلی روزانه")),
            baseline_table_ref=raw.get("baseline_table_ref"),
            columns=[ColumnDictionaryEntry.from_dict(item) for item in cols_raw],
        )


def build_default_data_dictionary(
    construct_type: str = "academic_stress_daily",
    construct_label_fa: str = "استرس تحصیلی روزانه",
    scale_min: float | None = 0.0,
    scale_max: float | None = 10.0,
    instrument_id: str = "TO_BE_DEFINED",
    instrument_version: str = "TO_BE_DEFINED",
    prediction_cutoff: str = "end_of_local_day",
) -> DataDictionary:
    """Create a complete Section 6.1/6.2 default Data Dictionary with explicit TO_BE_DEFINED markers."""
    return DataDictionary(
        schema_version=SCHEMA_VERSION,
        construct_type=construct_type,
        construct_label_fa=construct_label_fa,
        baseline_table_ref=None,
        columns=[
            ColumnDictionaryEntry(
                name="participant_id",
                definition="شناسهٔ مستعار و غیرخالی شرکت‌کننده با حفظ صفرهای ابتدایی (مثلاً 001).",
                unit="string_id",
                score_direction="neutral",
                source="study_registry",
                aggregation_rule="exact_key",
                allowed_min=None,
                allowed_max=None,
                available_at="known_at_enrollment",
                required=True,
                role="id",
                time_varying=False,
                instrument_id="N/A",
                instrument_version="N/A",
            ),
            ColumnDictionaryEntry(
                name="date",
                definition="تاریخ تقویمی محلی کامل در قالب استاندارد ISO (YYYY-MM-DD).",
                unit="iso_date",
                score_direction="neutral",
                source="calendar",
                aggregation_rule="local_calendar_day",
                allowed_min=None,
                allowed_max=None,
                available_at="start_of_local_day",
                required=True,
                role="date",
                time_varying=True,
                instrument_id="N/A",
                instrument_version="N/A",
            ),
            ColumnDictionaryEntry(
                name="stress",
                definition=f"نمرهٔ مشاهده‌شدهٔ سازهٔ '{construct_label_fa}' در همان روز.",
                unit="scale_score",
                score_direction="higher_is_worse",
                source="ema_daily",
                aggregation_rule="TO_BE_DEFINED",
                allowed_min=scale_min,
                allowed_max=scale_max,
                available_at=prediction_cutoff,
                required=True,
                role="target",
                time_varying=True,
                instrument_id=instrument_id,
                instrument_version=instrument_version,
            ),
            ColumnDictionaryEntry(
                name="quality_coverage",
                definition="نسبت پوشش معتبر داده‌های حسگر در پنجره‌های مورد انتظار روز (۰ تا ۱؛ نبود داده NaN است).",
                unit="ratio_0_1",
                score_direction="higher_is_better",
                source="sensor_daily",
                aggregation_rule="observed_over_expected_windows",
                allowed_min=0.0,
                allowed_max=1.0,
                available_at=prediction_cutoff,
                required=False,
                role="quality",
                time_varying=True,
                instrument_id="TO_BE_DEFINED",
                instrument_version="TO_BE_DEFINED",
            ),
            ColumnDictionaryEntry(
                name="feature_activity",
                definition="شاخص روزانهٔ فعالیت/تحرک استخراج‌شده از حسگر تا زمان قطع پیش‌بینی.",
                unit="activity_index",
                score_direction="neutral",
                source="sensor_daily",
                aggregation_rule="daily_summary_before_cutoff",
                allowed_min=0.0,
                allowed_max=None,
                available_at=prediction_cutoff,
                required=False,
                role="feature",
                time_varying=True,
                instrument_id="TO_BE_DEFINED",
                instrument_version="TO_BE_DEFINED",
            ),
            ColumnDictionaryEntry(
                name="feature_sleep_minutes",
                definition="مدت تخمینی خواب به دقیقه (تنها در صورت محاسبهٔ معتبر تا پیش از زمان قطع).",
                unit="minutes",
                score_direction="neutral",
                source="sensor_daily",
                aggregation_rule="daily_sleep_duration_before_cutoff",
                allowed_min=0.0,
                allowed_max=1440.0,
                available_at=prediction_cutoff,
                required=False,
                role="feature",
                time_varying=True,
                instrument_id="TO_BE_DEFINED",
                instrument_version="TO_BE_DEFINED",
            ),
            ColumnDictionaryEntry(
                name="feature_exam",
                definition="شاخص وجود امتحان طبق برنامهٔ رسمی معلوم تا زمان پیش‌بینی (۰ یا ۱).",
                unit="binary_0_1",
                score_direction="neutral",
                source="academic_schedule",
                aggregation_rule="scheduled_calendar_indicator",
                allowed_min=0.0,
                allowed_max=1.0,
                available_at="known_in_advance",
                required=False,
                role="feature",
                time_varying=True,
                instrument_id="N/A",
                instrument_version="N/A",
            ),
        ],
    )


def save_data_dictionary(dictionary: DataDictionary, path: str | Path) -> Path:
    errors = dictionary.validate_entries()
    if errors:
        raise ValueError(" | ".join(errors))
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(dictionary.to_dict(), fh, ensure_ascii=False, indent=2)
    return out_path


def load_data_dictionary(path: str | Path) -> DataDictionary:
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    dictionary = DataDictionary.from_dict(raw)
    errors = dictionary.validate_entries()
    if errors:
        raise ValueError(" | ".join(errors))
    return dictionary
