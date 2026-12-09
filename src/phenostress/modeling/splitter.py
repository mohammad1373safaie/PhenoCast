from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from phenostress.contracts.models import EvaluationConfig


@dataclass(frozen=True)
class ChronologicalSplitInfo:
    split_series: pd.Series
    purge_reason_series: pd.Series
    train_start_date: str
    val_start_date: str
    test_start_date: str
    last_origin_date: str
    total_calendar_days: int
    n_purged_train_val: int
    n_purged_val_test: int
    n_train_eligible: int
    n_val_eligible: int
    n_test_eligible: int


def assign_chronological_splits(
    df: pd.DataFrame,
    eval_config: EvaluationConfig,
) -> tuple[ChronologicalSplitInfo | None, list[str]]:
    """
    Chronological date-based split (default 0.60 / 0.20 / 0.20) with explicit boundary purging.

    Rules (Section 10.4 & TIME03):
      - Train rows MUST satisfy: origin_date < val_start_date AND target_date < val_start_date
      - Validation rows MUST satisfy: val_start_date <= origin_date < test_start_date AND target_date < test_start_date
      - Test rows satisfy: origin_date >= test_start_date
      - Any row crossing a split boundary (target_date >= next_split_start) is explicitly marked
        split="purged" so no future boundary label can leak into an earlier split.
    """
    errors: list[str] = []
    if df.empty:
        return None, ["جدول ویژگی برای تقسیم زمانی خالی است."]

    origin_dt = pd.to_datetime(df["origin_date"], format="%Y-%m-%d")
    target_dt = pd.to_datetime(df["target_date"], format="%Y-%m-%d")

    min_d = origin_dt.min()
    max_d = origin_dt.max()
    total_calendar_days = int((max_d - min_d).days) + 1

    if total_calendar_days < eval_config.min_calendar_days:
        errors.append(
            f"طول تقویمی داده ({total_calendar_days} روز) کمتر از حداقل فنی اجرای نمونه "
            f"({eval_config.min_calendar_days} روز) است."
        )
        return None, errors

    unique_dates = sorted(origin_dt.unique())
    n_dates = len(unique_dates)
    val_idx = int(n_dates * eval_config.train_fraction)
    test_idx = int(n_dates * (eval_config.train_fraction + eval_config.validation_fraction))

    if val_idx <= 0 or test_idx <= val_idx or test_idx >= n_dates:
        errors.append(
            "تعداد تاریخ‌های یکتا برای ایجاد سه بخش مجزای آموزش، اعتبارسنجی و آزمون کافی نیست."
        )
        return None, errors

    val_start_dt = unique_dates[val_idx]
    test_start_dt = unique_dates[test_idx]

    split = pd.Series("test", index=df.index, dtype="string")
    purge_reason = pd.Series("", index=df.index, dtype="string")

    # Train region
    in_train_origin = origin_dt < val_start_dt
    train_purged = in_train_origin & (target_dt >= val_start_dt)
    train_clean = in_train_origin & (target_dt < val_start_dt)
    split.loc[train_clean] = "train"
    split.loc[train_purged] = "purged"
    purge_reason.loc[train_purged] = "boundary_purged_train_val"

    # Validation region
    in_val_origin = (origin_dt >= val_start_dt) & (origin_dt < test_start_dt)
    val_purged = in_val_origin & (target_dt >= test_start_dt)
    val_clean = in_val_origin & (target_dt < test_start_dt)
    split.loc[val_clean] = "validation"
    split.loc[val_purged] = "purged"
    purge_reason.loc[val_purged] = "boundary_purged_val_test"

    # Test region
    in_test_origin = origin_dt >= test_start_dt
    split.loc[in_test_origin] = "test"

    has_target = df["observed_target"].notna()
    n_train_el = int(((split == "train") & has_target).sum())
    n_val_el = int(((split == "validation") & has_target).sum())
    n_test_el = int(((split == "test") & has_target).sum())

    if n_train_el < eval_config.min_train_pairs:
        errors.append(
            f"تعداد جفت‌روزهای دارای هدف در بخش آموزش ({n_train_el}) کمتر از حداقل اجرایی ({eval_config.min_train_pairs}) است."
        )
    if n_val_el < eval_config.min_validation_pairs:
        errors.append(
            f"تعداد جفت‌روزهای دارای هدف در بخش اعتبارسنجی ({n_val_el}) کمتر از حداقل اجرایی ({eval_config.min_validation_pairs}) است."
        )
    if n_test_el < eval_config.min_test_pairs:
        errors.append(
            f"تعداد جفت‌روزهای دارای هدف در بخش آزمون ({n_test_el}) کمتر از حداقل اجرایی ({eval_config.min_test_pairs}) است."
        )

    if errors:
        return None, errors

    info = ChronologicalSplitInfo(
        split_series=split,
        purge_reason_series=purge_reason,
        train_start_date=pd.Timestamp(unique_dates[0]).strftime("%Y-%m-%d"),
        val_start_date=pd.Timestamp(val_start_dt).strftime("%Y-%m-%d"),
        test_start_date=pd.Timestamp(test_start_dt).strftime("%Y-%m-%d"),
        last_origin_date=pd.Timestamp(unique_dates[-1]).strftime("%Y-%m-%d"),
        total_calendar_days=total_calendar_days,
        n_purged_train_val=int(train_purged.sum()),
        n_purged_val_test=int(val_purged.sum()),
        n_train_eligible=n_train_el,
        n_val_eligible=n_val_el,
        n_test_eligible=n_test_el,
    )
    return info, []
