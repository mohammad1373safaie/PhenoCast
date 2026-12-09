from __future__ import annotations

import numpy as np
import pandas as pd


def compute_pairwise_cluster_bootstrap(
    predictions_df: pd.DataFrame,
    baseline_model_id: str = "population_ridge",
    candidate_model_ids: list[str] | None = None,
    split: str = "test",
    scenario: str = "known_participant_future",
    n_bootstrap: int = 400,
    seed: int = 7,
    data_mode: str = "synthetic",
) -> pd.DataFrame:
    """
    Section 12.2 fair pairwise model comparison:
      - Aligns candidate vs baseline on the EXACT SAME (fold_id, participant_id, origin_date)
        rows where BOTH models are score_eligible=True.
      - Computes per-participant MAE on common days and equal-participant-weighted difference:
            delta_macro_mae = mean_p(MAE_p(candidate) - MAE_p(baseline))
        (negative => candidate has lower error; positive => candidate is WORSE than baseline).
      - Uses participant-level cluster bootstrap (resampling participants with replacement,
        NEVER treating repeated participant-days as independent observations).
      - Reports both models' individual coverage rates and an honest Persian verdict (SCI01).
    """
    if predictions_df.empty:
        return pd.DataFrame()

    df = predictions_df.copy()
    if "fold_id" not in df.columns:
        df["fold_id"] = "fold_0"

    split_df = df[df["split"] == split].copy()
    if split_df.empty:
        return pd.DataFrame()

    # Scenario participant eligibility filter
    if scenario == "unseen_participant":
        split_df = split_df[split_df["known_participant"] == False]  # noqa: E712
    else:
        split_df = split_df[split_df["known_participant"] == True]  # noqa: E712

    available_models = list(dict.fromkeys(split_df["model_id"].astype(str).tolist()))
    if baseline_model_id not in available_models:
        return pd.DataFrame()

    candidates = (
        [m for m in candidate_model_ids if m in available_models and m != baseline_model_id]
        if candidate_model_ids is not None
        else [m for m in available_models if m != baseline_model_id]
    )

    def _model_coverage(model_name: str) -> float:
        m_df = split_df[split_df["model_id"] == model_name]
        n_target = int(m_df["observed_target"].notna().sum())
        n_elig = int((m_df["score_eligible"] == True).sum())  # noqa: E712
        return float(n_elig / n_target) if n_target > 0 else float("nan")

    base_elig = split_df[
        (split_df["model_id"] == baseline_model_id) & (split_df["score_eligible"] == True)  # noqa: E712
    ][["fold_id", "participant_id", "origin_date", "observed_target", "predicted_value"]].rename(
        columns={"predicted_value": "pred_base"}
    )
    base_cov = _model_coverage(baseline_model_id)

    rows: list[dict[str, object]] = []
    for idx_c, cand_id in enumerate(candidates):
        cand_elig = split_df[
            (split_df["model_id"] == cand_id) & (split_df["score_eligible"] == True)  # noqa: E712
        ][["fold_id", "participant_id", "origin_date", "predicted_value"]].rename(
            columns={"predicted_value": "pred_cand"}
        )
        cand_cov = _model_coverage(cand_id)

        common = pd.merge(
            base_elig,
            cand_elig,
            on=["fold_id", "participant_id", "origin_date"],
            how="inner",
        )
        if common.empty:
            rows.append(
                {
                    "split": split,
                    "scenario": scenario,
                    "data_mode": data_mode,
                    "baseline_model_id": baseline_model_id,
                    "candidate_model_id": cand_id,
                    "n_common_participants": 0,
                    "n_common_rows": 0,
                    "baseline_macro_mae_common": float("nan"),
                    "candidate_macro_mae_common": float("nan"),
                    "delta_macro_mae": float("nan"),
                    "ci_95_low": float("nan"),
                    "ci_95_high": float("nan"),
                    "bootstrap_se": float("nan"),
                    "prob_candidate_better": float("nan"),
                    "baseline_coverage_rate": base_cov,
                    "candidate_coverage_rate": cand_cov,
                    "n_bootstrap": int(n_bootstrap),
                    "verdict_fa": "روز مشترک قابل ارزیابی بین دو مدل وجود ندارد.",
                }
            )
            continue

        common["abs_err_base"] = np.abs(common["observed_target"] - common["pred_base"])
        common["abs_err_cand"] = np.abs(common["observed_target"] - common["pred_cand"])

        # Equal weight per participant on common days
        per_p = (
            common.groupby("participant_id", sort=True)[["abs_err_base", "abs_err_cand"]]
            .mean()
            .reset_index()
        )
        p_base = per_p["abs_err_base"].to_numpy(dtype=float)
        p_cand = per_p["abs_err_cand"].to_numpy(dtype=float)
        p_diff = p_cand - p_base  # < 0 means candidate is better; > 0 means candidate is worse

        n_p = len(p_diff)
        base_macro = float(np.mean(p_base))
        cand_macro = float(np.mean(p_cand))
        obs_delta = float(np.mean(p_diff))

        # Deterministic participant-level cluster bootstrap
        rng = np.random.default_rng(int(seed) + 1009 * (idx_c + 1))
        boot_indices = rng.integers(0, n_p, size=(int(n_bootstrap), n_p))
        boot_deltas = np.mean(p_diff[boot_indices], axis=1)

        ci_low = float(np.percentile(boot_deltas, 2.5))
        ci_high = float(np.percentile(boot_deltas, 97.5))
        boot_se = float(np.std(boot_deltas, ddof=1)) if len(boot_deltas) > 1 else 0.0
        prob_better = float(np.mean(boot_deltas < 0.0))

        # Honest scientific verdict (SCI01: never hide worse or inconclusive performance)
        if ci_high < 0.0:
            verdict_fa = "خطای کمتر نسبت به خط مبنا (بازهٔ اطمینان ۹۵٪ زیر صفر)"
        elif ci_low > 0.0:
            verdict_fa = "عملکرد ضعیف‌تر از خط مبنا (بازهٔ اطمینان ۹۵٪ بالای صفر)"
        elif obs_delta > 0.0:
            verdict_fa = "عملکرد ضعیف‌تر در برآورد نقطه‌ای و از نظر آماری بی‌نتیجه (بازهٔ اطمینان شامل صفر)"
        else:
            verdict_fa = "تفاوت از نظر آماری بی‌نتیجه (بازهٔ اطمینان ۹۵٪ شامل صفر)"

        rows.append(
            {
                "split": split,
                "scenario": scenario,
                "data_mode": data_mode,
                "baseline_model_id": baseline_model_id,
                "candidate_model_id": cand_id,
                "n_common_participants": int(n_p),
                "n_common_rows": int(len(common)),
                "baseline_macro_mae_common": base_macro,
                "candidate_macro_mae_common": cand_macro,
                "delta_macro_mae": obs_delta,
                "ci_95_low": ci_low,
                "ci_95_high": ci_high,
                "bootstrap_se": boot_se,
                "prob_candidate_better": prob_better,
                "baseline_coverage_rate": base_cov,
                "candidate_coverage_rate": cand_cov,
                "n_bootstrap": int(n_bootstrap),
                "verdict_fa": verdict_fa,
            }
        )

    return pd.DataFrame(rows)
