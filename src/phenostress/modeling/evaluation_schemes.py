from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from phenostress.contracts.models import EvaluationConfig


@dataclass(frozen=True)
class EvaluationFoldSpec:
    fold_id: str
    scenario: str
    split_mode: str
    split_series: pd.Series
    purge_reason_series: pd.Series
    known_participant_series: pd.Series
    train_start_date: str
    val_start_date: str
    test_start_date: str
    test_end_date: str
    n_purged_train_val: int
    n_purged_val_test: int
    n_train_eligible: int
    n_val_eligible: int
    n_test_eligible: int
    held_out_participants: tuple[str, ...] = ()


def classify_history_stage(
    past_errors_count: np.ndarray,
    min_personal_errors: int,
) -> np.ndarray:
    """
    Section 12.1 explicit history regime tagging for new/known participants:
      - 'no_history'      : 0 past observed outcome errors (cold start)
      - 'warm_up_history' : 1 .. min_personal_errors - 1 past errors
      - 'with_history'    : >= min_personal_errors past errors (personalization active)
    """
    stages = np.full(len(past_errors_count), "with_history", dtype=object)
    stages = np.where(past_errors_count == 0, "no_history", stages)
    stages = np.where(
        (past_errors_count > 0) & (past_errors_count < min_personal_errors),
        "warm_up_history",
        stages,
    )
    return stages


def generate_forward_temporal_folds(
    df: pd.DataFrame,
    eval_config: EvaluationConfig,
) -> tuple[list[EvaluationFoldSpec], list[str]]:
    """
    Section 12.1: Multi-fold expanding_forward or rolling_forward chronological evaluation
    for known_participant_future with explicit boundary purging on EVERY fold (TIME03).
    Test windows are strictly forward in time and non-overlapping across folds.
    """
    errors: list[str] = []
    if df.empty:
        return [], ["جدول ویژگی برای ارزیابی چندبرشی خالی است."]

    origin_dt = pd.to_datetime(df["origin_date"], format="%Y-%m-%d")
    target_dt = pd.to_datetime(df["target_date"], format="%Y-%m-%d")

    min_d = origin_dt.min()
    max_d = origin_dt.max()
    total_calendar_days = int((max_d - min_d).days) + 1
    if total_calendar_days < eval_config.min_calendar_days:
        return [], [
            f"طول تقویمی داده ({total_calendar_days} روز) کمتر از حداقل فنی ({eval_config.min_calendar_days} روز) است."
        ]

    unique_dates = sorted(origin_dt.unique())
    n_dates = len(unique_dates)
    n_folds = int(eval_config.n_temporal_folds)
    if n_folds < 2:
        return [], ["تعداد برش‌های زمانی (n_temporal_folds) باید حداقل ۲ باشد."]

    # Reserve ~36% of timeline across non-overlapping forward test folds and ~15% for validation
    test_block_len = max(3, int(round(n_dates * 0.36 / n_folds)))
    val_len = max(4, int(round(n_dates * 0.15)))
    min_initial_train = max(7, n_dates - (n_folds * test_block_len) - val_len)

    if min_initial_train < 7 or (min_initial_train + val_len + n_folds * test_block_len) > n_dates:
        # Fallback tighter sizing if timeline is compact
        test_block_len = max(2, (n_dates // (n_folds + 3)))
        val_len = max(3, test_block_len)
        min_initial_train = n_dates - (n_folds * test_block_len) - val_len

    if min_initial_train < 5:
        return [], [
            f"تعداد تاریخ‌های یکتا ({n_dates}) برای ساخت {n_folds} برش زمانی رو به جلو با پنجرهٔ آموزش و اعتبارسنجی کافی نیست."
        ]

    rolling_window = (
        int(eval_config.rolling_train_days)
        if eval_config.rolling_train_days is not None
        else min_initial_train
    )

    folds: list[EvaluationFoldSpec] = []
    has_target = df["observed_target"].notna()

    for k in range(n_folds):
        test_end_idx = n_dates - (n_folds - 1 - k) * test_block_len
        test_start_idx = test_end_idx - test_block_len
        val_start_idx = test_start_idx - val_len
        if eval_config.split == "rolling_forward":
            train_start_idx = max(0, val_start_idx - rolling_window)
        else:
            train_start_idx = 0

        train_start_dt = unique_dates[train_start_idx]
        val_start_dt = unique_dates[val_start_idx]
        test_start_dt = unique_dates[test_start_idx]
        test_end_dt = unique_dates[test_end_idx - 1]
        test_upper_exclusive = unique_dates[test_end_idx] if test_end_idx < n_dates else None

        split = pd.Series("future_unreached", index=df.index, dtype="string")
        purge_reason = pd.Series("", index=df.index, dtype="string")

        # Pre-window (only for rolling_forward)
        pre_mask = origin_dt < train_start_dt
        split.loc[pre_mask] = "excluded_pre_window"
        purge_reason.loc[pre_mask] = "before_rolling_train_window"

        # Train region: strictly train_start <= origin < val_start AND target < val_start
        in_train = (origin_dt >= train_start_dt) & (origin_dt < val_start_dt)
        train_purged = in_train & (target_dt >= val_start_dt)
        train_clean = in_train & (target_dt < val_start_dt)
        split.loc[train_clean] = "train"
        split.loc[train_purged] = "purged"
        purge_reason.loc[train_purged] = "boundary_purged_train_val"

        # Validation region: strictly val_start <= origin < test_start AND target < test_start
        in_val = (origin_dt >= val_start_dt) & (origin_dt < test_start_dt)
        val_purged = in_val & (target_dt >= test_start_dt)
        val_clean = in_val & (target_dt < test_start_dt)
        split.loc[val_clean] = "validation"
        split.loc[val_purged] = "purged"
        purge_reason.loc[val_purged] = "boundary_purged_val_test"

        # Test region: strictly test_start <= origin < test_upper_exclusive
        if test_upper_exclusive is not None:
            in_test = (origin_dt >= test_start_dt) & (origin_dt < test_upper_exclusive)
            after_test = origin_dt >= test_upper_exclusive
            split.loc[after_test] = "future_unreached"
            purge_reason.loc[after_test] = "after_fold_test_window"
        else:
            in_test = origin_dt >= test_start_dt
        split.loc[in_test] = "test"

        n_train_el = int(((split == "train") & has_target).sum())
        n_val_el = int(((split == "validation") & has_target).sum())
        n_test_el = int(((split == "test") & has_target).sum())

        if n_train_el < 5 or n_val_el < 2 or n_test_el < 2:
            errors.append(
                f"برش زمانی fold_{k + 1} جفت‌روز دارای هدف کافی ندارد "
                f"(آموزش={n_train_el}، اعتبارسنجی={n_val_el}، آزمون={n_test_el})."
            )
            continue

        train_pids = set(
            df.loc[(split == "train") & has_target, "participant_id"].astype(str).unique()
        )
        known_p = df["participant_id"].astype(str).isin(train_pids)

        folds.append(
            EvaluationFoldSpec(
                fold_id=f"fold_{k + 1}",
                scenario="known_participant_future",
                split_mode=eval_config.split,
                split_series=split,
                purge_reason_series=purge_reason,
                known_participant_series=known_p,
                train_start_date=pd.Timestamp(train_start_dt).strftime("%Y-%m-%d"),
                val_start_date=pd.Timestamp(val_start_dt).strftime("%Y-%m-%d"),
                test_start_date=pd.Timestamp(test_start_dt).strftime("%Y-%m-%d"),
                test_end_date=pd.Timestamp(test_end_dt).strftime("%Y-%m-%d"),
                n_purged_train_val=int(train_purged.sum()),
                n_purged_val_test=int(val_purged.sum()),
                n_train_eligible=n_train_el,
                n_val_eligible=n_val_el,
                n_test_eligible=n_test_el,
            )
        )

    if errors or not folds:
        return [], errors or ["هیچ برش زمانی معتبری ساخته نشد."]
    return folds, []


def generate_unseen_participant_folds(
    df: pd.DataFrame,
    eval_config: EvaluationConfig,
    seed: int,
) -> tuple[list[EvaluationFoldSpec], list[str]]:
    """
    Section 12.1 & EVAL03: Held-out new-student evaluation (Group K-Fold over participant_id).
    Held-out participants NEVER appear in train or validation (zero leakage into population
    model fitting, imputation, scaling, fixed weight selection, or adaptive gate optimization).
    Development participants are split chronologically into train + validation with purging.
    """
    if df.empty:
        return [], ["جدول ویژگی برای ارزیابی دانشجوی جدید خالی است."]

    unique_pids = sorted(df["participant_id"].astype(str).unique().tolist())
    n_pids = len(unique_pids)
    if n_pids < 3:
        return [], [
            f"برای ارزیابی دانشجوی جدید حداقل ۳ شرکت‌کننده نیاز است (تعداد فعلی: {n_pids})."
        ]

    n_folds = min(int(eval_config.n_participant_folds), n_pids)
    if n_folds < 2:
        return [], ["تعداد برش‌های شرکت‌کننده (n_participant_folds) باید حداقل ۲ باشد."]

    rng = np.random.default_rng(int(seed))
    shuffled_pids = list(unique_pids)
    rng.shuffle(shuffled_pids)
    pid_groups = [list(arr) for arr in np.array_split(shuffled_pids, n_folds) if len(arr) > 0]

    origin_dt = pd.to_datetime(df["origin_date"], format="%Y-%m-%d")
    target_dt = pd.to_datetime(df["target_date"], format="%Y-%m-%d")
    has_target = df["observed_target"].notna()

    # Chronological train/val ratio within development participants
    dev_total_frac = eval_config.train_fraction + eval_config.validation_fraction
    dev_train_ratio = eval_config.train_fraction / dev_total_frac if dev_total_frac > 0 else 0.75

    folds: list[EvaluationFoldSpec] = []
    errors: list[str] = []

    for k, held_out_list in enumerate(pid_groups):
        held_out_set = set(held_out_list)
        is_held_out = df["participant_id"].astype(str).isin(held_out_set)
        is_dev = ~is_held_out

        dev_dates = sorted(origin_dt.loc[is_dev].unique())
        if len(dev_dates) < 10:
            errors.append(
                f"برش دانشجوی جدید fold_{k + 1} تاریخ کافی در گروه توسعه ندارد ({len(dev_dates)} روز)."
            )
            continue

        val_idx = max(4, min(len(dev_dates) - 3, int(round(len(dev_dates) * dev_train_ratio))))
        val_start_dt = dev_dates[val_idx]

        split = pd.Series("test", index=df.index, dtype="string")
        purge_reason = pd.Series("", index=df.index, dtype="string")

        # Development participants -> chronological train / purged / validation
        dev_train_origin = is_dev & (origin_dt < val_start_dt)
        dev_train_purged = dev_train_origin & (target_dt >= val_start_dt)
        dev_train_clean = dev_train_origin & (target_dt < val_start_dt)
        dev_val = is_dev & (origin_dt >= val_start_dt)

        split.loc[dev_train_clean] = "train"
        split.loc[dev_train_purged] = "purged"
        purge_reason.loc[dev_train_purged] = "boundary_purged_dev_train_val"
        split.loc[dev_val] = "validation"

        # Held-out new students -> strictly test ONLY (never train, never validation)
        split.loc[is_held_out] = "test"

        n_train_el = int(((split == "train") & has_target).sum())
        n_val_el = int(((split == "validation") & has_target).sum())
        n_test_el = int(((split == "test") & has_target).sum())

        if n_train_el < 5 or n_val_el < 2 or n_test_el < 1:
            errors.append(
                f"برش دانشجوی جدید fold_{k + 1} دادهٔ کافی ندارد "
                f"(آموزش={n_train_el}، اعتبارسنجی={n_val_el}، آزمون={n_test_el})."
            )
            continue

        train_pids = set(
            df.loc[(split == "train") & has_target, "participant_id"].astype(str).unique()
        )
        # Guarantee zero intersection between train participants and held-out participants
        assert train_pids.isdisjoint(held_out_set)
        known_p = df["participant_id"].astype(str).isin(train_pids)

        held_out_dates = sorted(origin_dt.loc[is_held_out].unique())
        folds.append(
            EvaluationFoldSpec(
                fold_id=f"pfold_{k + 1}",
                scenario="unseen_participant",
                split_mode="participant_group_kfold",
                split_series=split,
                purge_reason_series=purge_reason,
                known_participant_series=known_p,
                train_start_date=pd.Timestamp(dev_dates[0]).strftime("%Y-%m-%d"),
                val_start_date=pd.Timestamp(val_start_dt).strftime("%Y-%m-%d"),
                test_start_date=pd.Timestamp(held_out_dates[0]).strftime("%Y-%m-%d"),
                test_end_date=pd.Timestamp(held_out_dates[-1]).strftime("%Y-%m-%d"),
                n_purged_train_val=int(dev_train_purged.sum()),
                n_purged_val_test=0,
                n_train_eligible=n_train_el,
                n_val_eligible=n_val_el,
                n_test_eligible=n_test_el,
                held_out_participants=tuple(sorted(held_out_list)),
            )
        )

    if errors or not folds:
        return [], errors or ["هیچ برش معتبری برای سناریوی دانشجوی جدید ساخته نشد."]
    return folds, []
