"""
Phase 12: Statistical Inference & Significance Testing for PhenoStress.

Provides publication-grade longitudinal statistical inference for Q1 journals:
  1. Participant-level Cluster Bootstrap 95% Confidence Intervals (preserving
     within-participant temporal dependence across repeated daily observations).
  2. Paired Wilcoxon signed-rank tests on participant-level MAE differences
     with Holm-Bonferroni step-down family-wise error correction and matched-pairs
     rank-biserial effect size (r_rb).
  3. Standalone CLI and seamless drop-in integration for Phase 8 (Hybrid Gate v2)
     and Phase 11 (Deep Sequence LSTM / Transformer) benchmarks.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def holm_bonferroni_adjust(p_values: Sequence[float]) -> np.ndarray:
    """
    Apply Holm-Bonferroni step-down correction to a sequence of p-values.

    NaN p-values are preserved as NaN and excluded from the family size m.
    Adjusted p-values are guaranteed monotonic in sorted order and capped at 1.0.
    """
    p_arr = np.asarray(p_values, dtype=float)
    adj = np.full_like(p_arr, np.nan, dtype=float)
    valid_idx = np.where(np.isfinite(p_arr))[0]
    m = len(valid_idx)
    if m == 0:
        return adj

    valid_p = p_arr[valid_idx]
    order = np.argsort(valid_p, kind="mergesort")
    sorted_p = valid_p[order]

    running_max = 0.0
    adjusted_sorted = np.empty(m, dtype=float)
    for rank, p_val in enumerate(sorted_p):
        factor = m - rank
        val = min(1.0, float(p_val) * factor)
        running_max = max(running_max, val)
        adjusted_sorted[rank] = running_max

    adj_valid = np.empty(m, dtype=float)
    adj_valid[order] = adjusted_sorted
    adj[valid_idx] = adj_valid
    return adj


def compute_participant_level_errors(
    pred_df: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    participant_col: str = "participant_id",
    target_col: str = "observed_target",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Aggregate row-level test predictions to participant-level MAE, MSE, and valid day counts.

    Returns:
        mae_pivot: DataFrame indexed by participant_id with columns = model_cols (mean abs error)
        mse_pivot: DataFrame indexed by participant_id with columns = model_cols (mean sq error)
        n_pivot:   DataFrame indexed by participant_id with columns = model_cols (valid day count)
    """
    if participant_col not in pred_df.columns or target_col not in pred_df.columns:
        raise ValueError(f"pred_df must contain '{participant_col}' and '{target_col}'.")
    if not model_cols:
        raise ValueError("model_cols must be non-empty.")

    df = pred_df.copy()
    df[participant_col] = df[participant_col].astype("string").str.strip()
    y_true = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=float)

    participants = sorted(df[participant_col].dropna().unique().tolist())
    mae_dict: dict[str, list[float]] = {m: [] for m in model_cols}
    mse_dict: dict[str, list[float]] = {m: [] for m in model_cols}
    n_dict: dict[str, list[int]] = {m: [] for m in model_cols}

    pid_series = df[participant_col].to_numpy()
    pid_to_indices = {
        pid: np.where(pid_series == pid)[0] for pid in participants
    }

    for m in model_cols:
        if m not in df.columns:
            raise ValueError(f"Model prediction column '{m}' not found in pred_df.")
        y_pred = pd.to_numeric(df[m], errors="coerce").to_numpy(dtype=float)
        for pid in participants:
            idx = pid_to_indices[pid]
            yt = y_true[idx]
            yp = y_pred[idx]
            valid = np.isfinite(yt) & np.isfinite(yp)
            n_val = int(valid.sum())
            n_dict[m].append(n_val)
            if n_val == 0:
                mae_dict[m].append(np.nan)
                mse_dict[m].append(np.nan)
            else:
                err = yt[valid] - yp[valid]
                mae_dict[m].append(float(np.mean(np.abs(err))))
                mse_dict[m].append(float(np.mean(err ** 2)))

    mae_pivot = pd.DataFrame(mae_dict, index=participants)
    mse_pivot = pd.DataFrame(mse_dict, index=participants)
    n_pivot = pd.DataFrame(n_dict, index=participants)
    mae_pivot.index.name = participant_col
    mse_pivot.index.name = participant_col
    n_pivot.index.name = participant_col
    return mae_pivot, mse_pivot, n_pivot


def cluster_bootstrap_ci(
    pred_df: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    participant_col: str = "participant_id",
    target_col: str = "observed_target",
    n_boot: int = 2000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Compute participant-level cluster bootstrap confidence intervals for
    Participant-Macro MAE, Overall MAE, and Overall RMSE.

    Resampling is performed at the participant (cluster) level with replacement,
    preserving arbitrary within-person autocorrelation across repeated days.
    """
    if n_boot < 50:
        raise ValueError("n_boot must be at least 50.")
    if not (0.5 <= ci_level < 1.0):
        raise ValueError("ci_level must be in [0.5, 1.0).")

    mae_pivot, mse_pivot, n_pivot = compute_participant_level_errors(
        pred_df, model_cols, participant_col=participant_col, target_col=target_col
    )

    alpha = 1.0 - ci_level
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    rng = np.random.default_rng(seed)

    rows = []
    for m in model_cols:
        n_i = n_pivot[m].to_numpy(dtype=float)
        mae_i = mae_pivot[m].to_numpy(dtype=float)
        mse_i = mse_pivot[m].to_numpy(dtype=float)
        valid_p = (n_i > 0) & np.isfinite(mae_i) & np.isfinite(mse_i)

        n_v = n_i[valid_p]
        mae_v = mae_i[valid_p]
        mse_v = mse_i[valid_p]
        k = len(n_v)
        total_rows = int(n_v.sum())

        if k == 0 or total_rows == 0:
            rows.append(
                {
                    "model": m,
                    "n_participants": 0,
                    "n_test_rows": 0,
                    "participant_macro_mae": np.nan,
                    "macro_mae_ci_low": np.nan,
                    "macro_mae_ci_high": np.nan,
                    "macro_mae_se": np.nan,
                    "overall_mae": np.nan,
                    "overall_mae_ci_low": np.nan,
                    "overall_mae_ci_high": np.nan,
                    "overall_rmse": np.nan,
                    "overall_rmse_ci_low": np.nan,
                    "overall_rmse_ci_high": np.nan,
                }
            )
            continue

        # Point estimates
        pt_macro_mae = float(np.mean(mae_v))
        sum_abs_v = mae_v * n_v
        sum_sq_v = mse_v * n_v
        pt_overall_mae = float(np.sum(sum_abs_v) / np.sum(n_v))
        pt_overall_rmse = float(np.sqrt(np.sum(sum_sq_v) / np.sum(n_v)))

        # Vectorized cluster bootstrap draws: shape (n_boot, k)
        idx = rng.integers(0, k, size=(n_boot, k))
        boot_macro_mae = np.mean(mae_v[idx], axis=1)
        boot_n_sum = np.sum(n_v[idx], axis=1)
        boot_overall_mae = np.sum(sum_abs_v[idx], axis=1) / boot_n_sum
        boot_overall_rmse = np.sqrt(np.sum(sum_sq_v[idx], axis=1) / boot_n_sum)

        rows.append(
            {
                "model": m,
                "n_participants": k,
                "n_test_rows": total_rows,
                "participant_macro_mae": pt_macro_mae,
                "macro_mae_ci_low": float(np.percentile(boot_macro_mae, lo_q)),
                "macro_mae_ci_high": float(np.percentile(boot_macro_mae, hi_q)),
                "macro_mae_se": float(np.std(boot_macro_mae, ddof=1)),
                "overall_mae": pt_overall_mae,
                "overall_mae_ci_low": float(np.percentile(boot_overall_mae, lo_q)),
                "overall_mae_ci_high": float(np.percentile(boot_overall_mae, hi_q)),
                "overall_rmse": pt_overall_rmse,
                "overall_rmse_ci_low": float(np.percentile(boot_overall_rmse, lo_q)),
                "overall_rmse_ci_high": float(np.percentile(boot_overall_rmse, hi_q)),
            }
        )

    out = pd.DataFrame(rows).sort_values("participant_macro_mae", ascending=True, ignore_index=True)
    return out


def paired_wilcoxon_holm(
    pred_df: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    participant_col: str = "participant_id",
    target_col: str = "observed_target",
    reference_model: str | None = None,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """
    Run paired Wilcoxon signed-rank tests on participant-level MAE differences
    (MAE_model_a - MAE_model_b) with Holm-Bonferroni correction.

    Negative mean_diff_mae / median_diff_mae means model_a has LOWER error (better)
    than model_b.
    """
    mae_pivot, _, _ = compute_participant_level_errors(
        pred_df, model_cols, participant_col=participant_col, target_col=target_col
    )

    if reference_model is not None:
        if reference_model not in model_cols:
            raise ValueError(f"reference_model '{reference_model}' not in model_cols.")
        pairs = [(reference_model, m) for m in model_cols if m != reference_model]
    else:
        pairs = list(combinations(model_cols, 2))

    records = []
    for m_a, m_b in pairs:
        a = mae_pivot[m_a].to_numpy(dtype=float)
        b = mae_pivot[m_b].to_numpy(dtype=float)
        valid = np.isfinite(a) & np.isfinite(b)
        n_pairs = int(valid.sum())
        if n_pairs < 2:
            records.append(
                {
                    "model_a": m_a,
                    "model_b": m_b,
                    "n_paired_participants": n_pairs,
                    "mean_mae_a": float(np.nanmean(a)) if n_pairs else np.nan,
                    "mean_mae_b": float(np.nanmean(b)) if n_pairs else np.nan,
                    "mean_diff_mae": np.nan,
                    "median_diff_mae": np.nan,
                    "pct_participants_a_better": np.nan,
                    "wilcoxon_stat": np.nan,
                    "p_raw": np.nan,
                    "rank_biserial_r": np.nan,
                }
            )
            continue

        av = a[valid]
        bv = b[valid]
        diff = av - bv
        nonzero = diff[np.abs(diff) > 1e-12]

        mean_diff = float(np.mean(diff))
        median_diff = float(np.median(diff))
        pct_a_better = float(100.0 * np.mean(diff < -1e-12))

        if len(nonzero) == 0:
            stat_val = 0.0
            p_raw = 1.0
            r_rb = 0.0
        else:
            res = stats.wilcoxon(nonzero, alternative=alternative, zero_method="wilcox")
            stat_val = float(res.statistic)
            p_raw = float(res.pvalue)
            # Matched-pairs rank-biserial correlation: r_rb = (W+ - W-) / (W+ + W-)
            # Negative r_rb indicates model_a has lower MAE than model_b.
            ranks = stats.rankdata(np.abs(nonzero))
            w_pos = float(np.sum(ranks[nonzero > 0]))
            w_neg = float(np.sum(ranks[nonzero < 0]))
            denom = w_pos + w_neg
            r_rb = float((w_pos - w_neg) / denom) if denom > 0 else 0.0

        records.append(
            {
                "model_a": m_a,
                "model_b": m_b,
                "n_paired_participants": n_pairs,
                "mean_mae_a": float(np.mean(av)),
                "mean_mae_b": float(np.mean(bv)),
                "mean_diff_mae": mean_diff,
                "median_diff_mae": median_diff,
                "pct_participants_a_better": pct_a_better,
                "wilcoxon_stat": stat_val,
                "p_raw": p_raw,
                "rank_biserial_r": r_rb,
            }
        )

    out = pd.DataFrame(records)
    if len(out) > 0:
        out["p_holm"] = holm_bonferroni_adjust(out["p_raw"].to_numpy(dtype=float))
        out["significant_holm_05"] = out["p_holm"] < 0.05
        out = out.sort_values(["p_holm", "p_raw"], ascending=True, ignore_index=True)
    else:
        out["p_holm"] = pd.Series(dtype=float)
        out["significant_holm_05"] = pd.Series(dtype=bool)
    return out


def run_statistical_inference_suite(
    pred_df: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    output_dir: str | Path | None = None,
    participant_col: str = "participant_id",
    target_col: str = "observed_target",
    reference_model: str | None = None,
    n_boot: int = 2000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """
    Execute the complete Phase 12 statistical inference suite:
      - Cluster Bootstrap 95% CIs (participant-level)
      - Paired Wilcoxon signed-rank + Holm-Bonferroni (all pairs AND vs best model)
    Optionally saves CSV reports to output_dir.
    """
    ci_df = cluster_bootstrap_ci(
        pred_df,
        model_cols,
        participant_col=participant_col,
        target_col=target_col,
        n_boot=n_boot,
        ci_level=ci_level,
        seed=seed,
    )

    best_model = reference_model
    if best_model is None and len(ci_df) > 0 and pd.notna(ci_df.loc[0, "model"]):
        best_model = str(ci_df.loc[0, "model"])

    vs_best_df = (
        paired_wilcoxon_holm(
            pred_df,
            model_cols,
            participant_col=participant_col,
            target_col=target_col,
            reference_model=best_model,
        )
        if best_model is not None and len(model_cols) >= 2
        else pd.DataFrame()
    )

    all_pairs_df = (
        paired_wilcoxon_holm(
            pred_df,
            model_cols,
            participant_col=participant_col,
            target_col=target_col,
            reference_model=None,
        )
        if len(model_cols) >= 2
        else pd.DataFrame()
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        ci_df.to_csv(out_path / "cluster_bootstrap_ci.csv", index=False, encoding="utf-8-sig")
        vs_best_df.to_csv(out_path / "wilcoxon_vs_best_holm.csv", index=False, encoding="utf-8-sig")
        all_pairs_df.to_csv(out_path / "pairwise_wilcoxon_holm.csv", index=False, encoding="utf-8-sig")

    return {
        "cluster_bootstrap_ci": ci_df,
        "wilcoxon_vs_best_holm": vs_best_df,
        "pairwise_wilcoxon_holm": all_pairs_df,
    }


def _detect_model_columns(
    df: pd.DataFrame,
    *,
    participant_col: str,
    target_col: str,
    explicit_models: Iterable[str] | None = None,
) -> list[str]:
    if explicit_models:
        return [c.strip() for c in explicit_models if c.strip()]
    excluded = {participant_col, target_col, "date", "split", "history_stage"}
    return [
        c for c in df.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Phase 12: Cluster Bootstrap 95% CI & Paired Wilcoxon (Holm-Bonferroni) Suite"
    )
    parser.add_argument("--predictions-csv", required=True, help="CSV with participant_id, observed_target, and model prediction columns")
    parser.add_argument("--output-dir", required=True, help="Directory to write statistical inference CSV tables")
    parser.add_argument("--participant-col", default="participant_id")
    parser.add_argument("--target-col", default="observed_target")
    parser.add_argument("--models", default="", help="Optional comma-separated model column names")
    parser.add_argument("--reference-model", default="", help="Optional reference model name (defaults to best Macro MAE)")
    parser.add_argument("--n-boot", type=int, default=2000, help="Number of participant-level cluster bootstrap replicates")
    parser.add_argument("--ci-level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    pred_df = pd.read_csv(args.predictions_csv, dtype={args.participant_col: "string"})
    explicit = [m for m in args.models.split(",") if m.strip()] if args.models else None
    model_cols = _detect_model_columns(
        pred_df,
        participant_col=args.participant_col,
        target_col=args.target_col,
        explicit_models=explicit,
    )
    if not model_cols:
        raise ValueError("No numeric model prediction columns detected in predictions CSV.")

    ref = args.reference_model.strip() or None
    results = run_statistical_inference_suite(
        pred_df,
        model_cols,
        output_dir=args.output_dir,
        participant_col=args.participant_col,
        target_col=args.target_col,
        reference_model=ref,
        n_boot=args.n_boot,
        ci_level=args.ci_level,
        seed=args.seed,
    )

    print("\n=== Phase 12: Participant-Level Cluster Bootstrap 95% CI ===")
    print(results["cluster_bootstrap_ci"][
        ["model", "n_participants", "participant_macro_mae", "macro_mae_ci_low", "macro_mae_ci_high", "overall_rmse"]
    ].to_string(index=False))

    print("\n=== Phase 12: Paired Wilcoxon Signed-Rank vs. Best Model (Holm-Bonferroni) ===")
    if len(results["wilcoxon_vs_best_holm"]) > 0:
        print(results["wilcoxon_vs_best_holm"][
            ["model_a", "model_b", "n_paired_participants", "mean_diff_mae", "pct_participants_a_better", "p_raw", "p_holm", "significant_holm_05", "rank_biserial_r"]
        ].to_string(index=False))


if __name__ == "__main__":
    main()