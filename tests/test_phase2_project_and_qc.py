from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from phenostress.contracts.models import ColumnMapping, StudyConfig
from phenostress.data.importer import import_dataset
from phenostress.data.synthetic import SyntheticSpec, generate_synthetic_dataset
from phenostress.data.validator import save_quality_report, validate_dataset
from phenostress.features.builder import build_features
from phenostress.project.dictionary import (
    ColumnDictionaryEntry,
    load_data_dictionary,
    save_data_dictionary,
)
from phenostress.project.manager import ProjectManager
from phenostress.services.experiment_service import ExperimentService

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


def test_project_creation_open_decisions_and_construct_protection(tmp_path: Path) -> None:
    """Sections 5, 19, 22: Project persists construct, TO_BE_DEFINED decisions, and blocks construct mixing."""
    proj_dir = tmp_path / "پروژه پژوهشی استرس"
    pm, spec = ProjectManager.create_project(
        project_dir=proj_dir,
        project_name="پایلوت استرس تحصیلی",
        study_id="academic_pilot_01",
        construct_type="academic_stress_daily",
        construct_label_fa="استرس تحصیلی روزانه",
        data_mode="synthetic",
    )

    assert pm.project_json_path.exists()
    assert pm.study_config_path.exists()
    assert pm.dictionary_path.exists()
    assert "instrument_id" in spec.unresolved_decisions()
    assert "daily_aggregation_rule" in spec.unresolved_decisions()

    # Updating a decision removes it from unresolved TO_BE_DEFINED list
    updated = pm.update_open_decision("instrument_id", "PSS-Academic-Daily-v1")
    assert "instrument_id" not in updated.unresolved_decisions()

    # Attaching dataset with a different psychological construct MUST fail explicitly (Section 5)
    svc = ExperimentService(workspace_dir=tmp_path / "ws")
    imp, _, _ = svc.attach_dataset_to_project(
        project_dir=proj_dir,
        source=SAMPLES_DIR / "sample_daily_synthetic.csv",
        construct_type="ema_momentary_general_stress",
    )
    assert imp.status == "error"
    assert any("ناسازگاری سازه" in e for e in imp.errors)

    # Deletion requires explicit project_id confirmation (Section 19)
    with pytest.raises(ValueError, match="تأیید صریح"):
        pm.delete_project(confirm_project_id="wrong_id")
    assert proj_dir.exists()

    pm.delete_project(confirm_project_id=spec.project_id)
    assert not proj_dir.exists()


def test_data_dictionary_full_schema_and_qc_validation(tmp_path: Path) -> None:
    """Sections 6.2 & 8: feature_dictionary.json roundtrip, feature range check, unit mismatch, quality_report.json."""
    dictionary = load_data_dictionary(SAMPLES_DIR / "sample_feature_dictionary.json")
    stress_col = dictionary.get_column("stress")
    assert stress_col is not None
    assert stress_col.score_direction == "higher_is_worse"
    assert stress_col.source == "ema_daily"
    assert stress_col.aggregation_rule == "TO_BE_DEFINED"
    assert stress_col.available_at == "end_of_local_day"
    assert stress_col.required is True

    # Roundtrip save/load with custom entry
    dictionary.upsert_column(
        ColumnDictionaryEntry(
            name="feature_screen_minutes",
            definition="زمان روشن‌بودن صفحه تلفن در روز.",
            unit="minutes",
            score_direction="neutral",
            source="sensor_daily",
            aggregation_rule="daily_sum",
            allowed_min=0.0,
            allowed_max=1440.0,
            available_at="end_of_local_day",
            required=False,
        )
    )
    saved_path = save_data_dictionary(dictionary, tmp_path / "feature_dictionary.json")
    reloaded = load_data_dictionary(saved_path)
    assert reloaded.get_column("feature_screen_minutes") is not None

    # 1. Valid sample daily CSV passes QC and exports quality_report.json
    cfg = StudyConfig(data_mode="synthetic")
    imp = import_dataset(SAMPLES_DIR / "sample_daily_synthetic.csv", ColumnMapping(), cfg)
    assert imp.dataset is not None
    qc = validate_dataset(imp.dataset, dictionary)
    assert qc.is_valid is True
    assert qc.summary["missing_calendar_days"] == 1
    assert "missing_calendar_days_reconstructed" in qc.summary["exclusion_reasons"]

    qc_file = save_quality_report(qc, tmp_path / "quality_report.json")
    qc_loaded = json.loads(qc_file.read_text(encoding="utf-8"))
    assert qc_loaded["is_valid"] is True
    assert qc_loaded["data_mode"] == "synthetic"
    assert len(qc_loaded["per_participant"]) == 2

    # 2. Feature out of allowed range (sleep > 1440 min) produces Persian error naming exact column
    bad_range_csv = tmp_path / "bad_sleep.csv"
    bad_range_csv.write_text(
        "participant_id,date,stress,quality_coverage,feature_sleep_minutes\n"
        "001,2026-11-01,5.0,0.8,1800.0\n",
        encoding="utf-8",
    )
    imp_bad = import_dataset(bad_range_csv, ColumnMapping(), cfg)
    assert imp_bad.dataset is not None
    qc_bad = validate_dataset(imp_bad.dataset, dictionary)
    assert qc_bad.is_valid is False
    assert any("feature_sleep_minutes" in e and "محدودهٔ مجاز" in e for e in qc_bad.errors)

    # 3. Unit mismatch (hours instead of minutes) produces Persian error naming exact column
    imp_unit = import_dataset(
        SAMPLES_DIR / "sample_daily_synthetic.csv",
        ColumnMapping(),
        cfg,
        column_units={"feature_sleep_minutes": "hours"},
    )
    assert imp_unit.dataset is not None
    qc_unit = validate_dataset(imp_unit.dataset, dictionary)
    assert qc_unit.is_valid is False
    assert any("feature_sleep_minutes" in e and "ناسازگاری واحد" in e for e in qc_unit.errors)


def test_DATA01_to_DATA05_on_sample_files_and_edge_cases(tmp_path: Path) -> None:
    """Comprehensive Phase 2 verification of DATA01, DATA02, DATA03, DATA04, and DATA05."""
    cfg = StudyConfig(data_mode="synthetic")
    dictionary = load_data_dictionary(SAMPLES_DIR / "sample_feature_dictionary.json")

    # DATA01 + DATA03 + DATA04 on sample_daily_synthetic.csv (including UTF-8 BOM safe read)
    imp_single = import_dataset(SAMPLES_DIR / "sample_daily_synthetic.csv", ColumnMapping(), cfg)
    assert imp_single.status in ("ok", "warning") and imp_single.dataset is not None
    assert sorted(imp_single.dataset.data["participant_id"].unique().tolist()) == ["001", "002"]

    fset_single = build_features(imp_single.dataset, data_dictionary=dictionary)
    assert fset_single.table is not None
    p001 = fset_single.table[fset_single.table["participant_id"] == "001"].set_index("origin_date")
    # Day 2 (2026-11-02) was absent -> reconstructed; Day 1 target is Day 2 (NaN), NOT Day 3 (4.0)
    assert list(p001.index) == ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"]
    assert pd.isna(p001.loc["2026-11-01", "observed_target"])
    assert p001.loc["2026-11-02", "observed_target"] == 4.0
    # Empty quality_coverage stays NaN (never 1.0)
    assert pd.isna(p001.loc["2026-11-03", "quality_coverage"])

    # DATA05: Dual daily CSV outer join on sample_ema_synthetic.csv + sample_sensor_synthetic.csv
    imp_dual = import_dataset(
        {
            "ema": SAMPLES_DIR / "sample_ema_synthetic.csv",
            "sensor": SAMPLES_DIR / "sample_sensor_synthetic.csv",
        },
        ColumnMapping(),
        cfg,
    )
    assert imp_dual.status in ("ok", "warning") and imp_dual.dataset is not None
    jr = imp_dual.column_report["join_report"]
    assert jr["ema_only_rows"] == 2
    assert jr["sensor_only_rows"] == 2
    assert jr["matched_rows"] == 3
    assert jr["total_outer_rows"] == 7

    qc_dual = validate_dataset(imp_dual.dataset, dictionary)
    assert qc_dual.is_valid is True

    # DATA02 in dual-file import: duplicate in sensor CSV must fail explicitly
    dup_sensor = tmp_path / "dup_sensor.csv"
    dup_sensor.write_text(
        "participant_id,date,quality_coverage,feature_activity\n"
        "001,2026-11-02,0.8,45\n"
        "001,2026-11-02,0.9,50\n",
        encoding="utf-8",
    )
    imp_dup = import_dataset(
        {"ema": SAMPLES_DIR / "sample_ema_synthetic.csv", "sensor": dup_sensor},
        ColumnMapping(),
        cfg,
    )
    assert imp_dup.status == "error"
    assert any("تکراری" in e for e in imp_dup.errors)

    # DATA04 invalid quality_coverage (1.4) + UTF-8 BOM CSV
    bom_csv = tmp_path / "bom_invalid_cov.csv"
    bom_csv.write_text(
        "\ufeffparticipant_id,date,stress,quality_coverage\n"
        "001,2026-11-01,5.0,1.4\n",
        encoding="utf-8",
    )
    imp_bom = import_dataset(bom_csv, ColumnMapping(), cfg)
    assert imp_bom.dataset is not None
    assert imp_bom.dataset.data.loc[0, "participant_id"] == "001"
    qc_bom = validate_dataset(imp_bom.dataset, dictionary)
    assert qc_bom.is_valid is False
    assert any("quality_coverage" in e for e in qc_bom.errors)


def test_UI01_changing_input_dataset_invalidates_previous_run_result(tmp_path: Path) -> None:
    """
    UI01: After executing an experiment on Dataset A, replacing/modifying the input to Dataset B
    MUST immediately mark the previous run result as stale so old results are NEVER attributed
    to new data, and re-running MUST produce a fresh run_id with is_result_stale=False.
    """
    proj_dir = tmp_path / "proj_ui01"
    svc = ExperimentService(workspace_dir=tmp_path / "ws_ui01")
    pm, _ = svc.create_project(
        project_dir=proj_dir,
        project_name="آزمون تغییر داده",
        study_id="ui01_study",
        construct_type="academic_stress_daily",
        data_mode="synthetic",
    )

    # Dataset A
    ds_a = generate_synthetic_dataset(
        SyntheticSpec(scenario_name="small", n_participants=8, n_days=40, seed=7)
    )
    csv_a = tmp_path / "dataset_a.csv"
    ds_a.data.to_csv(csv_a, index=False, encoding="utf-8")

    exp_a, qc_a, man_a, state_after_a = svc.run_project_experiment(
        project_dir=proj_dir,
        source=csv_a,
    )
    assert exp_a.status in ("ok", "warning")
    assert qc_a is not None and qc_a.is_valid is True
    assert man_a is not None
    assert state_after_a.has_previous_run is True
    assert state_after_a.is_result_stale is False
    assert state_after_a.last_run_id == exp_a.run_id
    assert (proj_dir / "quality_report.json").exists()

    # Now user changes the input dataset to Dataset B (different seed -> different content & hash)
    ds_b = generate_synthetic_dataset(
        SyntheticSpec(scenario_name="small", n_participants=8, n_days=40, seed=99)
    )
    csv_b = tmp_path / "dataset_b.csv"
    ds_b.data.to_csv(csv_b, index=False, encoding="utf-8")

    imp_b, qc_b, state_after_change = svc.attach_dataset_to_project(
        project_dir=proj_dir,
        source=csv_b,
    )
    assert imp_b.status in ("ok", "warning")
    assert qc_b is not None and qc_b.is_valid is True

    # UI01 critical assertion: previous result MUST be flagged stale and NOT attributed to Dataset B
    assert state_after_change.is_result_stale is True
    assert state_after_change.active_dataset_hash != state_after_change.last_run_dataset_hash
    assert "تغییر کرده است" in state_after_change.stale_reason_fa

    # Re-running on Dataset B creates a NEW run_id and clears stale status
    exp_b, _, man_b, state_after_b = svc.run_project_experiment(
        project_dir=proj_dir,
        source=csv_b,
    )
    assert exp_b.status in ("ok", "warning")
    assert man_b is not None
    assert exp_b.run_id != exp_a.run_id
    assert state_after_b.is_result_stale is False
    assert state_after_b.last_run_dataset_hash == state_after_b.active_dataset_hash
    assert "PySide6" not in sys.modules
