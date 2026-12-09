"""
Phase 14 TDD tests for Classic Dartmouth StudentLife Adapter & Secondary Validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from phenostress.data.studentlife_classic import (
    build_studentlife_daily_panel,
    remap_studentlife_stress_level,
)


def test_studentlife_stress_non_monotonic_remap() -> None:
    # Classic StudentLife: 5='Feeling great' (lowest), 3='Stressed out' (highest)
    assert remap_studentlife_stress_level("5") == 1.0
    assert remap_studentlife_stress_level(4) == 2.0
    assert remap_studentlife_stress_level("1") == 3.0
    assert remap_studentlife_stress_level(2) == 4.0
    assert remap_studentlife_stress_level("3") == 5.0
    assert np.isnan(remap_studentlife_stress_level(None))
    assert np.isnan(remap_studentlife_stress_level("bad"))


def test_build_studentlife_daily_panel_synthetic_archive(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    stress_dir = root / "EMA" / "response" / "Stress"
    act_dir = root / "sensing" / "activity"
    dark_dir = root / "sensing" / "dark"
    conv_dir = root / "sensing" / "conversation"
    gps_dir = root / "sensing" / "gps"
    for d in (stress_dir, act_dir, dark_dir, conv_dir, gps_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create 2 synthetic students over 12 days (Spring 2013 timestamps)
    base_ts = 1364788800  # 2013-04-01 00:00:00 EDT
    for uid in ("u00", "u01"):
        stress_records = []
        act_rows = []
        dark_rows = []
        conv_rows = []
        gps_rows = []
        for day in range(12):
            day_ts = base_ts + day * 86400
            raw_code = 3 if day % 2 == 0 else 5  # alternates Stressed out (5.0) and Feeling great (1.0)
            stress_records.append({"resp_time": day_ts + 14 * 3600, "level": str(raw_code)})
            act_rows.append({"timestamp": day_ts + 10 * 3600, "activity inference": 0})
            act_rows.append({"timestamp": day_ts + 11 * 3600, "activity inference": 1})
            dark_rows.append({"start": day_ts + 23 * 3600, "end": day_ts + 23 * 3600 + 6 * 3600})
            conv_rows.append({"start_timestamp": day_ts + 12 * 3600, "end_timestamp": day_ts + 12 * 3600 + 1800})
            gps_rows.append({"time": day_ts + 9 * 3600, "latitude": 43.7044, "longitude": -72.2887})
            gps_rows.append({"time": day_ts + 13 * 3600, "latitude": 43.7080, "longitude": -72.2850})

        (stress_dir / f"Stress_{uid}.json").write_text(json.dumps(stress_records), encoding="utf-8")
        pd.DataFrame(act_rows).to_csv(act_dir / f"activity_{uid}.csv", index=False)
        pd.DataFrame(dark_rows).to_csv(dark_dir / f"dark_{uid}.csv", index=False)
        pd.DataFrame(conv_rows).to_csv(conv_dir / f"conversation_{uid}.csv", index=False)
        pd.DataFrame(gps_rows).to_csv(gps_dir / f"gps_{uid}.csv", index=False)

    out_csv = tmp_path / "sl_daily.csv"
    panel = build_studentlife_daily_panel(tmp_path, output_csv=out_csv, min_stress_days_per_participant=10)
    assert out_csv.exists()
    assert set(panel["participant_id"].unique()) == {"u00", "u01"}
    assert len(panel) == 24
    # Verify monotonic stress values (only 1.0 and 5.0 from raw codes 5 and 3)
    assert set(panel["stress"].dropna().unique()) == {1.0, 5.0}
    assert panel["quality_coverage"].between(0.0, 1.0).all()
    assert "feature_fpp_nocturnal_disruption" in panel.columns
    assert "feature_fpp_sedentary_isolation" in panel.columns
    assert "feature_loc_distance_km" in panel.columns
    assert (panel["feature_loc_distance_km"] > 0.0).all()