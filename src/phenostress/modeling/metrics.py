from __future__ import annotations

import numpy as np
import pandas as pd


def _aggregate_group_metrics(
    group_df: pd.DataFrame,
    split_name: str,
    model_id: str,
    data_mode: str,
    scenario: str,
    extra_fields: dict[str, object] | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    extra = extra_fields or {}
    if scenario == "unseen_participant" and split_name == "test":
        scoped = group_df[group_df["known_participant"] == False]  # noqa: E712
    else:
        scoped = group_df[group_df["known_participant"] == True]  # noqa: E712

    target_avail = scoped[scoped["observed_target"].notna()]
    eligible = scoped[scoped["score_eligible"] == True]  # noqa: E712

    n_target_avail = int(len(target_avail))
    n_eligible = int(len(eligible))
    coverage_rate = float(n_eligible / n_target_avail) if n_target_avail > 0 else float("nan")

    if n_eligible == 0:
        summary = {
            "split": split_name,
            "model_id": str(model_id),
            "data_mode": data_mode,
            "scenario": scenario,
            **extra,
            "participant_macro_mae": float("nan"),
            "participant_macro_rmse": float("nan"),
            "overall_mae": float("nan"),
            "overall_rmse": float("nan"),
            "n_participants_evaluated": 0,
            "n_eligible_rows": 0,
            "n_target_available_rows": n_target_avail,
            "coverage_rate": coverage_rate,
            "mean_personal_weight": float("nan"),
        }
        return summary, []

    p_maes: list[float] = []
    p_rmses: list[float] = []
    person_rows: list[dict[str, object]] = []

    for pid, p_grp in eligible.groupby("participant_id", sort=True):
        y_true = p_grp["observed_target"].to_numpy(dtype=float)
        y_pred = p_grp["predicted_value"].to_numpy(dtype=float)
        abs_err = np.abs(y_true - y_pred)
        sq_err = (y_true - y_pred) ** 2

        p_mae = float(np.mean(abs_err))
        p_rmse = float(np.sqrt(np.mean(sq_err)))
        p_maes.append(p_mae)
        p_rmses.append(p_rmse)

        mean_pw = (
            float(p_grp["personal_weight"].mean())
            if "personal_weight" in p_grp.columns and p_grp["personal_weight"].notna().any()
            else 0.0
        )

        person_rows.append(
            {
                "split": split_name,
                "model_id": str(model_id),
                "participant_id": str(pid),
                "data_mode": data_mode,
                "scenario": scenario,
                **extra,
                "mae": p_mae,
                "rmse": p_rmse,
                "n_rows": int(len(p_grp)),
                "mean_personal_weight": mean_pw,
            }
        )

    all_y = eligible["observed_target"].to_numpy(dtype=float)
    all_pred = eligible["predicted_value"].to_numpy(dtype=float)
    overall_mae = float(np.mean(np.abs(all_y - all_pred)))
    overall_rmse = float(np.sqrt(np.mean((all_y - all_pred) ** 2)))

    mean_pw_all = (
        float(eligible["personal_weight"].mean())
        if "personal_weight" in eligible.columns and eligible["personal_weight"].notna().any()
        else 0.0
    )

    summary = {
        "split": split_name,
        "model_id": str(model_id),
        "data_mode": data_mode,
        "scenario": scenario,
        **extra,
        "participant_macro_mae": float(np.mean(p_maes)),
        "participant_macro_rmse": float(np.mean(p_rmses)),
        "overall_mae": overall_mae,
        "overall_rmse": overall_rmse,
        "n_participants_evaluated": int(len(p_maes)),
        "n_eligible_rows": n_eligible,
        "n_target_available_rows": n_target_avail,
        "coverage_rate": coverage_rate,
        "mean_personal_weight": mean_pw_all,
    }
    return summary, person_rows


def compute_evaluation_metrics(
    predictions_df: pd.DataFrame,
    data_mode: str,
    scenario: str = "known_participant_future",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Section 12.2 & Section 17:
      - Primary metric: `participant_macro_mae` (equal weight per participant, EVAL02).
      - Strictly separates `validation` and `test` splits.
      - For `known_participant_future`, evaluates ONLY `known_participant == True` & `score_eligible == True`.
      - For `unseen_participant`, evaluates held-out test students (`known_participant == False`) separately.
    """
    summary_rows: list[dict[str, object]] = []
    person_rows: list[dict[str, object]] = []

    for split_name in ("validation", "test"):
        split_df = predictions_df[predictions_df["split"] == split_name]
        if split_df.empty:
            continue
        for model_id, model_grp in split_df.groupby("model_id", sort=False):
            summary, p_rows = _aggregate_group_metrics(
                group_df=model_grp,
                split_name=split_name,
                model_id=str(model_id),
                data_mode=data_mode,
                scenario=scenario,
            )
            summary_rows.append(summary)
            person_rows.extend(p_rows)

    metrics_df = pd.DataFrame(summary_rows)
    per_person_df = pd.DataFrame(person_rows)
    if not per_person_df.empty:
        per_person_df["participant_id"] = per_person_df["participant_id"].astype("string")
    return metrics_df, per_person_df


def compute_history_stage_metrics(
    predictions_df: pd.DataFrame,
    data_mode: str,
    scenario: str = "unseen_participant",
) -> pd.DataFrame:
    """
    Section 12.1: Separate test-split performance breakdown by participant history regime:
      - 'no_history' (cold start, 0 past errors)
      - 'warm_up_history' (1 .. min_personal_errors - 1)
      - 'with_history' (>= min_personal_errors, personalization active)
    """
    if predictions_df.empty or "history_stage" not in predictions_df.columns:
        return pd.DataFrame()

    test_df = predictions_df[predictions_df["split"] == "test"]
    if test_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for stage in ("no_history", "warm_up_history", "with_history"):
        stage_df = test_df[test_df["history_stage"] == stage]
        if stage_df.empty:
            continue
        for model_id, model_grp in stage_df.groupby("model_id", sort=False):
            summary, _ = _aggregate_group_metrics(
                group_df=model_grp,
                split_name="test",
                model_id=str(model_id),
                data_mode=data_mode,
                scenario=scenario,
                extra_fields={"history_stage": stage},
            )
            rows.append(summary)
    return pd.DataFrame(rows)
