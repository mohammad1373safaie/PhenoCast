from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from phenostress.contracts.models import (
    CutoffPolicy,
    DatasetBundle,
    FeatureConfig,
    FeatureSet,
)
from phenostress.project.dictionary import DataDictionary
from phenostress.version import FEATURE_ENGINE_VERSION


def _build_feature_dictionary(
    custom_features: list[str],
    rolling_window: int,
    include_weekday: bool,
    cutoff_name: str,
    data_dictionary: DataDictionary | None = None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = [
        {
            "name": "feature_stress_today",
            "category": "stress_history",
            "definition": "نمرهٔ استرس مشاهده‌شده در همان روز مبدأ (t) مشروط به وصول پیش از زمان قطع.",
            "unit": "scale_score",
            "score_direction": "higher_is_worse",
            "source": "derived_from_ema",
            "aggregation_rule": "same_day_observed",
            "allowed_min": None,
            "allowed_max": None,
            "available_at": cutoff_name,
            "required": False,
            "role": "derived_feature",
            "time_varying": True,
            "window_days": 1,
            "lag_days": 0,
            "causal_rule": "observed_date <= origin_date and received_at <= cutoff_at",
        },
        {
            "name": "feature_stress_lag1",
            "category": "stress_history",
            "definition": "نمرهٔ استرس روز تقویمی قبل (t-1).",
            "unit": "scale_score",
            "score_direction": "higher_is_worse",
            "source": "derived_from_ema",
            "aggregation_rule": "calendar_lag_1d",
            "allowed_min": None,
            "allowed_max": None,
            "available_at": cutoff_name,
            "required": False,
            "role": "derived_feature",
            "time_varying": True,
            "window_days": 1,
            "lag_days": 1,
            "causal_rule": "observed_date == origin_date - 1d",
        },
        {
            "name": "feature_stress_mean7",
            "category": "rolling_summary",
            "definition": f"میانگین متحرک نمره‌های مشاهده‌شدهٔ استرس در {rolling_window} روز گذشته تا پایان روز مبدأ.",
            "unit": "scale_score",
            "score_direction": "higher_is_worse",
            "source": "derived_from_ema",
            "aggregation_rule": f"causal_rolling_mean_{rolling_window}d",
            "allowed_min": None,
            "allowed_max": None,
            "available_at": cutoff_name,
            "required": False,
            "role": "derived_feature",
            "time_varying": True,
            "window_days": rolling_window,
            "lag_days": 0,
            "causal_rule": f"mean(stress over [origin_date - {rolling_window - 1}d, origin_date])",
        },
        {
            "name": "feature_history_days",
            "category": "stress_history",
            "definition": "تعداد تجمعی روزهای دارای پاسخ معتبر استرس برای فرد تا پایان روز مبدأ.",
            "unit": "days",
            "score_direction": "neutral",
            "source": "derived_from_ema",
            "aggregation_rule": "causal_cumulative_count",
            "allowed_min": 0.0,
            "allowed_max": None,
            "available_at": cutoff_name,
            "required": False,
            "role": "derived_feature",
            "time_varying": True,
            "window_days": None,
            "lag_days": 0,
            "causal_rule": "count(non-null stress with date <= origin_date)",
        },
        {
            "name": "feature_coverage",
            "category": "data_quality",
            "definition": "پوشش کیفیت حسگر روز مبدأ در بازهٔ [0, 1]؛ نبود مقدار به صورت صریح NaN حفظ می‌شود.",
            "unit": "ratio_0_1",
            "score_direction": "higher_is_better",
            "source": "sensor_daily",
            "aggregation_rule": "observed_over_expected_windows",
            "allowed_min": 0.0,
            "allowed_max": 1.0,
            "available_at": cutoff_name,
            "required": False,
            "role": "derived_feature",
            "time_varying": True,
            "window_days": 1,
            "lag_days": 0,
            "causal_rule": "quality_coverage at origin_date",
        },
    ]

    if include_weekday:
        entries.extend(
            [
                {
                    "name": "feature_weekday_sin",
                    "category": "temporal_context",
                    "definition": "مولفهٔ سینوسی روز هفته برای روز مبدأ.",
                    "unit": "dimensionless",
                    "score_direction": "neutral",
                    "source": "calendar",
                    "aggregation_rule": "deterministic_cyclical_encoding",
                    "allowed_min": -1.0,
                    "allowed_max": 1.0,
                    "available_at": "known_in_advance",
                    "required": False,
                    "role": "derived_feature",
                    "time_varying": True,
                    "window_days": 1,
                    "lag_days": 0,
                    "causal_rule": "deterministic calendar function of origin_date",
                },
                {
                    "name": "feature_weekday_cos",
                    "category": "temporal_context",
                    "definition": "مولفهٔ کسینوسی روز هفته برای روز مبدأ.",
                    "unit": "dimensionless",
                    "score_direction": "neutral",
                    "source": "calendar",
                    "aggregation_rule": "deterministic_cyclical_encoding",
                    "allowed_min": -1.0,
                    "allowed_max": 1.0,
                    "available_at": "known_in_advance",
                    "required": False,
                    "role": "derived_feature",
                    "time_varying": True,
                    "window_days": 1,
                    "lag_days": 0,
                    "causal_rule": "deterministic calendar function of origin_date",
                },
            ]
        )

    for col in custom_features:
        user_entry = data_dictionary.get_column(col) if data_dictionary is not None else None
        if user_entry is not None:
            entries.append(
                {
                    **user_entry.to_dict(),
                    "category": "behavioral_same_day",
                    "window_days": 1,
                    "lag_days": 0,
                    "causal_rule": "observed_date == origin_date and received_at <= cutoff_at",
                }
            )
        else:
            entries.append(
                {
                    "name": col,
                    "category": "behavioral_same_day",
                    "definition": f"ویژگی ورودی روزانه '{col}' در روز مبدأ مشروط به وصول پیش از زمان قطع.",
                    "unit": "TO_BE_DEFINED",
                    "score_direction": "TO_BE_DEFINED",
                    "source": "TO_BE_DEFINED",
                    "aggregation_rule": "TO_BE_DEFINED",
                    "allowed_min": None,
                    "allowed_max": None,
                    "available_at": cutoff_name,
                    "required": False,
                    "role": "feature",
                    "time_varying": True,
                    "window_days": 1,
                    "lag_days": 0,
                    "causal_rule": "observed_date == origin_date and received_at <= cutoff_at",
                }
            )

    return entries


def build_features(
    dataset: DatasetBundle,
    feature_config: FeatureConfig | None = None,
    cutoff_policy: CutoffPolicy | None = None,
    data_dictionary: DataDictionary | None = None,
) -> FeatureSet:
    """
    Core contract: build_features(dataset, feature_config, cutoff_policy) -> FeatureSet.

    Enforces:
      - Explicit calendar day reconstruction per participant so day t+2 NEVER silently
        becomes the target for day t (DATA03).
      - Strict causal feature computation using ONLY dates <= origin_date (TIME01).
      - Explicit cutoff/received_at masking so records arriving after cutoff_at cannot
        enter features at origin_date (TIME02).
      - Explicit preservation of missing quality_coverage as NaN (DATA04).
    """
    fcfg = feature_config or FeatureConfig()
    policy = cutoff_policy or CutoffPolicy()
    warnings: list[str] = []
    errors: list[str] = []

    raw = dataset.data.copy()
    if raw.empty:
        errors.append("جدول ورودی برای ساخت ویژگی خالی است.")
        return FeatureSet(status="error", errors=errors, data_mode=dataset.data_mode)

    raw["participant_id"] = raw["participant_id"].astype("string").str.strip()
    raw["_dt"] = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="coerce")
    if raw["_dt"].isna().any():
        errors.append("تاریخ نامعتبر هنگام ساخت ویژگی مشاهده شد؛ ابتدا اعتبارسنجی را اجرا کنید.")
        return FeatureSet(status="error", errors=errors, data_mode=dataset.data_mode)

    raw["stress"] = pd.to_numeric(raw["stress"], errors="coerce")
    raw["quality_coverage"] = pd.to_numeric(raw["quality_coverage"], errors="coerce")

    custom_features = [c for c in raw.columns if c.startswith("feature_")]
    for col in custom_features:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    has_received_at = "received_at" in raw.columns and raw["received_at"].notna().any()
    if has_received_at:
        raw["_received_dt"] = pd.to_datetime(raw["received_at"], errors="coerce")
    else:
        raw["_received_dt"] = pd.NaT

    horizon = int(policy.horizon_calendar_days)
    rolling_w = int(fcfg.rolling_window_days)
    late_masked_count = 0

    participant_frames: list[pd.DataFrame] = []

    for pid, grp in raw.groupby("participant_id", sort=True):
        grp_sorted = grp.sort_values("_dt").copy()
        min_dt = grp_sorted["_dt"].min()
        max_dt = grp_sorted["_dt"].max()

        # Reconstruct full daily calendar per participant (DATA03)
        full_calendar = pd.date_range(start=min_dt, end=max_dt, freq="D")
        cal_df = pd.DataFrame({"_dt": full_calendar})
        merged = pd.merge(cal_df, grp_sorted, on="_dt", how="left")
        merged["participant_id"] = str(pid)

        cutoff_ts = merged["_dt"] + pd.Timedelta(
            hours=policy.cutoff_hour,
            minutes=policy.cutoff_minute,
            seconds=policy.cutoff_second,
        )
        merged["cutoff_at"] = cutoff_ts.dt.strftime("%Y-%m-%dT%H:%M:%S")
        merged["origin_date"] = merged["_dt"].dt.strftime("%Y-%m-%d")
        merged["target_date"] = (merged["_dt"] + pd.Timedelta(days=horizon)).dt.strftime("%Y-%m-%d")

        merged["observed_target"] = merged["stress"].shift(-horizon)
        if has_received_at:
            merged["target_received_at"] = merged["_received_dt"].shift(-horizon)
        else:
            merged["target_received_at"] = pd.NaT

        late_mask = pd.Series(False, index=merged.index)
        if has_received_at:
            late_mask = merged["_received_dt"].notna() & (merged["_received_dt"] > cutoff_ts)
            late_masked_count += int(late_mask.sum())

        avail_stress_today = merged["stress"].mask(late_mask, np.nan)
        avail_cov_today = merged["quality_coverage"].mask(late_mask, np.nan)

        if has_received_at:
            n_days = len(merged)
            stress_vals = merged["stress"].to_numpy(dtype=float)
            rec_ns = merged["_received_dt"].to_numpy()
            cut_ns = cutoff_ts.to_numpy()

            lag1_arr = np.full(n_days, np.nan, dtype=float)
            mean7_arr = np.full(n_days, np.nan, dtype=float)
            hist_arr = np.zeros(n_days, dtype=float)

            for i in range(n_days):
                rec_ok = pd.isna(rec_ns[: i + 1]) | (rec_ns[: i + 1] <= cut_ns[i])
                valid_so_far = stress_vals[: i + 1].copy()
                valid_so_far[~rec_ok] = np.nan

                if i >= 1:
                    lag1_arr[i] = valid_so_far[i - 1]

                w_start = max(0, i - rolling_w + 1)
                w_slice = valid_so_far[w_start : i + 1]
                valid_w = w_slice[~np.isnan(w_slice)]
                if len(valid_w) > 0:
                    mean7_arr[i] = float(np.mean(valid_w))

                hist_arr[i] = float(np.sum(~np.isnan(valid_so_far)))

            merged["feature_stress_today"] = avail_stress_today.to_numpy(dtype=float)
            merged["feature_stress_lag1"] = lag1_arr
            merged["feature_stress_mean7"] = mean7_arr
            merged["feature_history_days"] = hist_arr
        else:
            merged["feature_stress_today"] = avail_stress_today
            merged["feature_stress_lag1"] = merged["stress"].shift(1)
            merged["feature_stress_mean7"] = (
                merged["stress"].rolling(window=rolling_w, min_periods=1).mean()
            )
            merged["feature_history_days"] = merged["stress"].notna().cumsum().astype(float)

        merged["feature_coverage"] = avail_cov_today
        merged["quality_coverage"] = avail_cov_today

        if fcfg.include_weekday_cyclical:
            weekdays = merged["_dt"].dt.weekday.to_numpy(dtype=float)
            merged["feature_weekday_sin"] = np.sin(2.0 * np.pi * weekdays / 7.0)
            merged["feature_weekday_cos"] = np.cos(2.0 * np.pi * weekdays / 7.0)

        kept_custom: list[str] = []
        if fcfg.include_behavioral_features:
            for col in custom_features:
                merged[col] = merged[col].mask(late_mask, np.nan)
                kept_custom.append(col)

        out_cols = [
            "participant_id",
            "origin_date",
            "cutoff_at",
            "target_date",
            "observed_target",
            "quality_coverage",
            "target_received_at",
            "feature_stress_today",
            "feature_stress_lag1",
            "feature_stress_mean7",
            "feature_history_days",
            "feature_coverage",
        ]
        if fcfg.include_weekday_cyclical:
            out_cols.extend(["feature_weekday_sin", "feature_weekday_cos"])
        out_cols.extend(kept_custom)

        participant_frames.append(merged[out_cols])

    full_table = pd.concat(participant_frames, ignore_index=True)
    full_table["participant_id"] = full_table["participant_id"].astype("string")
    full_table.sort_values(["origin_date", "participant_id"], inplace=True, ignore_index=True)

    feature_columns = [
        "feature_stress_today",
        "feature_stress_lag1",
        "feature_stress_mean7",
        "feature_history_days",
        "feature_coverage",
    ]
    if fcfg.include_weekday_cyclical:
        feature_columns.extend(["feature_weekday_sin", "feature_weekday_cos"])
    if fcfg.include_behavioral_features:
        feature_columns.extend(custom_features)

    if late_masked_count > 0:
        warnings.append(
            f"تعداد {late_masked_count} رکورد به دلیل وصول دیرتر از زمان قطع (received_at > cutoff_at) از ویژگی‌های همان روز حذف شدند."
        )

    if not has_received_at:
        warnings.append(
            "زمان وصول (received_at) موجود نیست؛ ساخت ویژگی در حالت «ارزیابی گذشته‌نگر بر اساس زمان مشاهده» انجام شد."
        )

    feature_dict = _build_feature_dictionary(
        custom_features=custom_features if fcfg.include_behavioral_features else [],
        rolling_window=rolling_w,
        include_weekday=fcfg.include_weekday_cyclical,
        cutoff_name=policy.prediction_cutoff,
        data_dictionary=data_dictionary,
    )

    status = "warning" if warnings else "ok"
    return FeatureSet(
        status=status,
        warnings=warnings,
        errors=[],
        table=full_table,
        feature_columns=feature_columns,
        feature_dictionary=feature_dict,
        feature_engine_version=FEATURE_ENGINE_VERSION,
        cutoff_policy=policy,
        data_mode=dataset.data_mode,
        has_received_at=has_received_at,
        source_hashes=dataset.source_hashes,
        adapter_name=dataset.adapter_name,
        adapter_version=dataset.adapter_version,
        metadata={
            **dataset.metadata,
            "late_masked_records": late_masked_count,
            "horizon_calendar_days": horizon,
        },
    )
