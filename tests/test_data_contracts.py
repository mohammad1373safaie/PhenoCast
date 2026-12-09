from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from phenostress.contracts.models import ColumnMapping, StudyConfig
from phenostress.data.importer import import_dataset
from phenostress.data.validator import validate_dataset
from phenostress.features.builder import build_features


def test_DATA01_leading_zero_participant_id_preserved(tmp_path: Path) -> None:
    """DATA01: participant_id '001' in CSV must remain '001' after import, validation, and feature build."""
    csv_path = tmp_path / "data01.csv"
    csv_path.write_text(
        "participant_id,date,stress,quality_coverage,feature_activity\n"
        "001,2026-11-01,6,0.85,43\n"
        "001,2026-11-02,5,0.40,18\n"
        "001,2026-11-03,4,,35\n",
        encoding="utf-8",
    )

    cfg = StudyConfig(data_mode="synthetic")
    imp = import_dataset(csv_path, ColumnMapping(), cfg)
    assert imp.status in ("ok", "warning")
    assert imp.dataset is not None
    assert list(imp.dataset.data["participant_id"]) == ["001", "001", "001"]

    qc = validate_dataset(imp.dataset, {"scale_min": 0.0, "scale_max": 10.0})
    assert qc.is_valid is True

    fset = build_features(imp.dataset)
    assert fset.table is not None
    assert list(fset.table["participant_id"].unique()) == ["001"]


def test_DATA02_duplicate_participant_date_rejected(tmp_path: Path) -> None:
    """DATA02: Two rows for the same (participant_id, date) must fail explicitly with zero silent aggregation."""
    csv_path = tmp_path / "data02_dup.csv"
    csv_path.write_text(
        "participant_id,date,stress,quality_coverage\n"
        "001,2026-11-01,6,0.8\n"
        "001,2026-11-01,7,0.9\n"
        "001,2026-11-02,5,0.7\n",
        encoding="utf-8",
    )

    cfg = StudyConfig(data_mode="synthetic")
    imp = import_dataset(csv_path, ColumnMapping(), cfg)
    assert imp.status == "error"
    assert imp.dataset is None
    assert any("تکراری" in e for e in imp.errors)


def test_DATA03_missing_day2_never_uses_day3_as_day1_target(tmp_path: Path) -> None:
    """DATA03: When day 2 is missing, day 1 target MUST be NaN (not day 3), and day 2 target is day 3."""
    csv_path = tmp_path / "data03_gap.csv"
    csv_path.write_text(
        "participant_id,date,stress,quality_coverage,feature_activity\n"
        "001,2026-11-01,6,0.85,43\n"
        "001,2026-11-03,4,,35\n",
        encoding="utf-8",
    )

    cfg = StudyConfig(data_mode="synthetic")
    imp = import_dataset(csv_path, ColumnMapping(), cfg)
    assert imp.dataset is not None
    fset = build_features(imp.dataset)
    assert fset.table is not None

    tbl = fset.table.set_index("origin_date")
    assert list(tbl.index) == ["2026-11-01", "2026-11-02", "2026-11-03"]

    # Day 1 -> target_date is Day 2 -> observed_target MUST be NaN (NOT 4.0)
    assert tbl.loc["2026-11-01", "target_date"] == "2026-11-02"
    assert pd.isna(tbl.loc["2026-11-01", "observed_target"])

    # Reconstructed Day 2 -> target_date is Day 3 -> observed_target is 4.0
    assert tbl.loc["2026-11-02", "target_date"] == "2026-11-03"
    assert tbl.loc["2026-11-02", "observed_target"] == 4.0
    assert pd.isna(tbl.loc["2026-11-02", "feature_stress_today"])
    assert tbl.loc["2026-11-02", "feature_stress_lag1"] == 6.0


def test_DATA04_quality_coverage_missing_allowed_but_out_of_bounds_rejected(tmp_path: Path) -> None:
    """DATA04: Empty quality_coverage is valid (stays NaN, NOT 1.0); value 1.4 is explicitly rejected."""
    valid_csv = tmp_path / "data04_valid.csv"
    valid_csv.write_text(
        "participant_id,date,stress,quality_coverage\n"
        "001,2026-11-01,6,\n"
        "001,2026-11-02,5,0.75\n",
        encoding="utf-8",
    )
    cfg = StudyConfig(data_mode="synthetic")
    imp_ok = import_dataset(valid_csv, ColumnMapping(), cfg)
    assert imp_ok.dataset is not None
    qc_ok = validate_dataset(imp_ok.dataset, {"scale_min": 0.0, "scale_max": 10.0})
    assert qc_ok.is_valid is True
    assert pd.isna(imp_ok.dataset.data.loc[0, "quality_coverage"])

    invalid_csv = tmp_path / "data04_bad.csv"
    invalid_csv.write_text(
        "participant_id,date,stress,quality_coverage\n"
        "001,2026-11-01,6,1.4\n"
        "001,2026-11-02,5,0.5\n",
        encoding="utf-8",
    )
    imp_bad = import_dataset(invalid_csv, ColumnMapping(), cfg)
    assert imp_bad.dataset is not None
    qc_bad = validate_dataset(imp_bad.dataset, {"scale_min": 0.0, "scale_max": 10.0})
    assert qc_bad.is_valid is False
    assert any("quality_coverage" in e for e in qc_bad.errors)


def test_DATA05_dual_csv_outer_join_preserves_missing_source_day(tmp_path: Path) -> None:
    """DATA05: Outer join between EMA CSV and Sensor CSV keeps days absent from one source."""
    ema_csv = tmp_path / "ema.csv"
    ema_csv.write_text(
        "participant_id,date,stress\n"
        "001,2026-11-01,6\n"
        "001,2026-11-02,5\n",
        encoding="utf-8",
    )
    sensor_csv = tmp_path / "sensor.csv"
    sensor_csv.write_text(
        "participant_id,date,quality_coverage,feature_activity\n"
        "001,2026-11-02,0.8,50\n"
        "001,2026-11-03,0.9,62\n",
        encoding="utf-8",
    )

    cfg = StudyConfig(data_mode="synthetic")
    imp = import_dataset({"ema": ema_csv, "sensor": sensor_csv}, ColumnMapping(), cfg)
    assert imp.status in ("ok", "warning")
    assert imp.dataset is not None
    merged = imp.dataset.data.sort_values("date").reset_index(drop=True)
    assert list(merged["date"]) == ["2026-11-01", "2026-11-02", "2026-11-03"]
    assert pd.isna(merged.loc[0, "quality_coverage"])
    assert pd.isna(merged.loc[2, "stress"])
    assert np.isclose(merged.loc[2, "feature_activity"], 62.0)
