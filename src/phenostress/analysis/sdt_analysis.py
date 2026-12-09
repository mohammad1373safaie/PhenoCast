"""Phase 15: Signal Detection Theory (SDT), ROC & FP/FN Reduction Analysis for PhenoCast.

Evaluates continuous next-day stress forecasts from either:
- Wide-format benchmark files (`test_predictions.csv` from Phases 8, 11, 12, 13, 14)
- Long-format desktop run files (`predictions.csv` from Tab 1)

Computes per-model TP, FP, TN, FN, FPR, FNR, Sensitivity (Hit Rate), Specificity (CR Rate),
Precision, F1, AUC-ROC, SDT d' (with Hautus log-linear correction), criterion c, and
exact relative FP and FN reductions (%) versus the selected baseline (e.g., Population_Ridge).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
def _roc_curve_and_auc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact ROC curve and trapezoidal AUC using pure NumPy."""
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    distinct = np.where(np.diff(s_sorted))[0]
    thresh_idx = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    pos = float(tps[-1])
    neg = float(fps[-1])
    if pos <= 0 or neg <= 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")
    tpr = tps / pos
    fpr = fps / neg
    auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    return fpr, tpr, auc


META_COLUMNS = {
    "participant_id",
    "origin_date",
    "target_date",
    "date",
    "observed_target",
    "y_true",
    "target_value",
    "stress",
    "split",
    "fold",
    "history_stage",
    "history_days",
    "invalid_reason",
    "prediction_id",
    "run_id",
    "prior_stress_days",
    "cold_start_bin",
}


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_predictions_long_or_wide(csv_path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Load predictions CSV (wide or long) into a standardized wide DataFrame.

    Returns
    -------
    wide_df : DataFrame containing `participant_id` (if available), `observed_target`,
              and one numeric prediction column per model.
    model_names : list[str]
    """
    path = Path(csv_path)
    df = pd.read_csv(path, low_memory=False)
    if df.empty:
        raise ValueError(f"فایل پیش‌بینی خالی است: {path}")

    # Filter to test split if a split column exists and has test rows
    if "split" in df.columns:
        test_mask = df["split"].astype(str).str.lower().isin({"test", "eval", "oos"})
        if test_mask.any():
            df = df.loc[test_mask].copy()

    target_col = _find_col(df, ("observed_target", "y_true", "target_value", "actual", "stress"))
    if target_col is None:
        raise ValueError(
            "ستون مقدار واقعی هدف (observed_target / y_true / target_value) در فایل یافت نشد."
        )

    model_col = _find_col(df, ("model_id", "model", "model_name"))
    pred_col = _find_col(df, ("predicted_value", "y_pred", "prediction", "pred"))

    # Case 1: Long format (Tab 1 predictions.csv)
    if model_col is not None and pred_col is not None:
        key_cols = [
            c for c in ("participant_id", "origin_date", "target_date", "date", "fold")
            if c in df.columns
        ]
        if not key_cols:
            df["_row_idx"] = df.groupby(model_col).cumcount()
            key_cols = ["_row_idx"]
        work = df[key_cols + [target_col, model_col, pred_col]].copy()
        work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
        work[pred_col] = pd.to_numeric(work[pred_col], errors="coerce")
        work = work.dropna(subset=[target_col])

        base_targets = (
            work.groupby(key_cols, dropna=False)[target_col]
            .first()
            .reset_index()
            .rename(columns={target_col: "observed_target"})
        )
        piv = work.pivot_table(
            index=key_cols, columns=model_col, values=pred_col, aggfunc="first"
        ).reset_index()
        wide = base_targets.merge(piv, on=key_cols, how="left")
        model_names = [c for c in piv.columns if not str(c).startswith("alpha__") and str(c) not in {"prior_stress_days", "cold_start_bin"} and c not in key_cols]
        return wide, model_names

    # Case 2: Wide format (Phases 8, 11, 12, 13, 14 test_predictions.csv)
    wide = df.copy()
    if target_col != "observed_target":
        wide["observed_target"] = pd.to_numeric(wide[target_col], errors="coerce")
    else:
        wide["observed_target"] = pd.to_numeric(wide["observed_target"], errors="coerce")

    model_names: list[str] = []
    for col in wide.columns:
        if (
            col in META_COLUMNS
            or col.startswith("_")
            or col.startswith("feature_")
            or col == "quality_coverage"
            or col.endswith("_alpha")
            or col.startswith("gate_alpha")
        ):
            continue
        vals = pd.to_numeric(wide[col], errors="coerce")
        if vals.notna().sum() >= 5:
            wide[col] = vals
            model_names.append(col)

    if not model_names:
        raise ValueError(
            "فایل انتخاب‌شده جدول ویژگی‌های خام است و ستون پیش‌بینی مدل ندارد. "
            "لطفاً فایل test_predictions.csv (خروجی تب ۳ یا ۴) یا predictions.csv (خروجی تب ۱) را انتخاب کنید."
        )
    return wide, model_names


def _hautus_dprime_and_c(tp: int, fn: int, fp: int, tn: int) -> tuple[float, float]:
    """Compute SDT sensitivity d' and criterion c with Hautus (1995) log-linear correction."""
    hit_rate = (tp + 0.5) / (tp + fn + 1.0)
    fa_rate = (fp + 0.5) / (fp + tn + 1.0)
    z_hit = float(norm.ppf(hit_rate))
    z_fa = float(norm.ppf(fa_rate))
    d_prime = z_hit - z_fa
    criterion_c = -0.5 * (z_hit + z_fa)
    return d_prime, criterion_c


def _pick_default_baseline(model_names: list[str], preferred: str | None = None) -> str:
    if preferred and preferred in model_names:
        return preferred
    for cand in model_names:
        low = cand.lower()
        if "population_ridge" in low or low == "ridge":
            return cand
    for cand in model_names:
        if "pop" in cand.lower() or "baseline" in cand.lower():
            return cand
    return model_names[-1]


def compute_sdt_fp_fn_analysis(
    predictions_csv: str | Path,
    *,
    output_dir: str | Path | None = None,
    threshold_mode: str = "absolute",
    threshold_value: float = 3.5,
    criterion_shift: float = 0.0,
    baseline_model: str | None = None,
) -> dict[str, Any]:
    """Compute SDT metrics, ROC curves, and FP/FN reductions for every model.

    Parameters
    ----------
    predictions_csv : path to `test_predictions.csv` or `predictions.csv`
    output_dir : optional directory to write `sdt_fp_fn_summary.csv` and `sdt_fp_fn_analysis.png`
    threshold_mode : 'absolute' (event = stress >= threshold_value) or
                     'personal_sd' (event = stress >= participant_mean + threshold_value * participant_sd)
    threshold_value : numeric threshold (default 3.5 for 1-5 stress scale; or SD multiplier e.g. 0.5)
    criterion_shift : optional shift added to prediction alarm threshold (`pred >= thresh + criterion_shift`)
    baseline_model : reference model for computing relative FP and FN reduction (%)
    """
    wide, model_names = load_predictions_long_or_wide(predictions_csv)
    y_true_cont = wide["observed_target"].to_numpy(dtype=float)

    if threshold_mode == "personal_sd" and "participant_id" in wide.columns:
        grp = wide.groupby("participant_id")["observed_target"]
        p_mean = grp.transform("mean").to_numpy(dtype=float)
        p_std = grp.transform("std").fillna(0.0).to_numpy(dtype=float)
        event_thresh = p_mean + float(threshold_value) * p_std
    else:
        event_thresh = np.full_like(y_true_cont, float(threshold_value), dtype=float)

    pred_thresh = event_thresh + float(criterion_shift)
    base_name = _pick_default_baseline(model_names, baseline_model)

    rows: list[dict[str, Any]] = []
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for m in model_names:
        y_pred_cont = wide[m].to_numpy(dtype=float)
        valid = np.isfinite(y_true_cont) & np.isfinite(y_pred_cont) & np.isfinite(event_thresh)
        if valid.sum() < 5:
            continue

        yt_bin = (y_true_cont[valid] >= event_thresh[valid]).astype(int)
        yp_bin = (y_pred_cont[valid] >= pred_thresh[valid]).astype(int)
        yp_score = y_pred_cont[valid] - event_thresh[valid]

        tp = int(np.sum((yt_bin == 1) & (yp_bin == 1)))
        fp = int(np.sum((yt_bin == 0) & (yp_bin == 1)))
        tn = int(np.sum((yt_bin == 0) & (yp_bin == 0)))
        fn = int(np.sum((yt_bin == 1) & (yp_bin == 0)))
        n_eval = tp + fp + tn + fn

        pos = tp + fn
        neg = fp + tn
        hit_rate = tp / pos if pos > 0 else np.nan
        fnr = fn / pos if pos > 0 else np.nan
        fpr = fp / neg if neg > 0 else np.nan
        cr_rate = tn / neg if neg > 0 else np.nan
        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan
        d_prime, crit_c = _hautus_dprime_and_c(tp, fn, fp, tn)

        if pos > 0 and neg > 0:
            fpr_arr, tpr_arr, auc_val = _roc_curve_and_auc(yt_bin, yp_score)
            roc_data[m] = (fpr_arr, tpr_arr, auc_val)
        else:
            auc_val = np.nan

        rows.append(
            {
                "model": m,
                "n_eval": n_eval,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "fpr_pct": fpr * 100.0 if np.isfinite(fpr) else np.nan,
                "fnr_pct": fnr * 100.0 if np.isfinite(fnr) else np.nan,
                "hit_rate_pct": hit_rate * 100.0 if np.isfinite(hit_rate) else np.nan,
                "specificity_pct": cr_rate * 100.0 if np.isfinite(cr_rate) else np.nan,
                "precision_pct": precision * 100.0 if np.isfinite(precision) else np.nan,
                "f1_score": f1,
                "auc_roc": auc_val,
                "d_prime": d_prime,
                "criterion_c": crit_c,
            }
        )

    if not rows:
        raise ValueError("هیچ مدل معتبری برای محاسبه‌ی شاخص‌های FP/FN یافت نشد.")

    summary_df = pd.DataFrame(rows)

    # Compute relative FP and FN reduction (%) vs baseline_model on FPR / FNR
    base_row = summary_df.loc[summary_df["model"] == base_name]
    if base_row.empty:
        base_name = str(summary_df.iloc[-1]["model"])
        base_row = summary_df.loc[summary_df["model"] == base_name]

    base_fpr = float(base_row["fpr_pct"].iloc[0])
    base_fnr = float(base_row["fnr_pct"].iloc[0])

    summary_df["fp_reduction_pct"] = summary_df["fpr_pct"].apply(
        lambda v: ((base_fpr - v) / base_fpr * 100.0) if (np.isfinite(base_fpr) and base_fpr > 0 and np.isfinite(v)) else 0.0
    )
    summary_df["fn_reduction_pct"] = summary_df["fnr_pct"].apply(
        lambda v: ((base_fnr - v) / base_fnr * 100.0) if (np.isfinite(base_fnr) and base_fnr > 0 and np.isfinite(v)) else 0.0
    )
    summary_df = summary_df.sort_values("auc_roc", ascending=False, na_position="last", ignore_index=True)

    chart_path: Path | None = None
    csv_out_path: Path | None = None
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        csv_out_path = out / "sdt_fp_fn_summary.csv"
        summary_df.to_csv(csv_out_path, index=False, encoding="utf-8-sig")
        chart_path = out / "sdt_fp_fn_analysis.png"
        plot_sdt_fp_fn_chart(
            summary_df,
            roc_data,
            baseline_model=base_name,
            threshold_desc=f"{threshold_mode} = {threshold_value:.2f} (shift {criterion_shift:+.2f})",
            out_path=chart_path,
        )

    return {
        "summary_df": summary_df,
        "baseline_model": base_name,
        "roc_data": roc_data,
        "csv_path": str(csv_out_path) if csv_out_path else None,
        "chart_path": str(chart_path) if chart_path else None,
    }


def plot_sdt_fp_fn_chart(
    summary_df: pd.DataFrame,
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]],
    *,
    baseline_model: str,
    threshold_desc: str,
    out_path: Path,
) -> None:
    """Render a 2-panel 300-DPI graphic: FP/FN Reduction Bars + ROC Curves."""
    navy = "#0F2942"
    teal = "#0F766E"
    amber = "#D97706"
    palette = ["#0F766E", "#0F2942", "#D97706", "#2563EB", "#7C3AED", "#DC2626", "#64748B"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.0), dpi=300,
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.30},
    )
    fig.patch.set_facecolor("white")

    # Panel A: Relative FP & FN Reduction (%) vs Baseline
    y = np.arange(len(summary_df))
    h = 0.36
    fp_red = summary_df["fp_reduction_pct"].to_numpy(dtype=float)
    fn_red = summary_df["fn_reduction_pct"].to_numpy(dtype=float)
    m_labels = [
        f"{m} (Baseline)" if m == baseline_model else str(m)
        for m in summary_df["model"].tolist()
    ]

    ax1.barh(y - h / 2, fp_red, h, color=teal, label="FP Reduction (%) vs Baseline")
    ax1.barh(y + h / 2, fn_red, h, color=amber, label="FN Reduction (%) vs Baseline")
    ax1.axvline(0, color="#334155", lw=1.1)

    max_abs = max(10.0, float(np.nanmax(np.abs(np.concatenate([fp_red, fn_red])))) * 1.25)
    for yi, fpr_v, fnr_v in zip(y, fp_red, fn_red):
        ax1.text(fpr_v + (0.6 if fpr_v >= 0 else -0.6), yi - h / 2, f"{fpr_v:+.1f}%",
                 va="center", ha="left" if fpr_v >= 0 else "right", fontsize=8.0, fontweight="bold", color=teal)
        ax1.text(fnr_v + (0.6 if fnr_v >= 0 else -0.6), yi + h / 2, f"{fnr_v:+.1f}%",
                 va="center", ha="left" if fnr_v >= 0 else "right", fontsize=8.0, fontweight="bold", color="#B45309")

    ax1.set_yticks(y)
    ax1.set_yticklabels(m_labels, fontsize=8.3, fontweight="bold", color="#0F172A")
    ax1.invert_yaxis()
    ax1.set_xlim(-max_abs, max_abs)
    ax1.set_xlabel("Relative Error Reduction (%) — Positive = Fewer Errors", fontsize=8.9, fontweight="bold", color="#0F172A")
    ax1.xaxis.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. FP & FN Error Reduction vs Baseline", fontsize=10.3, fontweight="bold", color=navy, pad=26)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=8.0)

    # Panel B: ROC Curves
    ax2.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.2, label="Chance (AUC = 0.500)")
    for idx, row in summary_df.head(7).iterrows():
        m = str(row["model"])
        if m not in roc_data:
            continue
        fpr_arr, tpr_arr, auc_val = roc_data[m]
        d_val = float(row["d_prime"])
        col = palette[idx % len(palette)]
        lw = 2.4 if idx == 0 else 1.7
        ax2.plot(fpr_arr, tpr_arr, color=col, lw=lw, label=f"{m} (AUC={auc_val:.3f}, d'={d_val:.2f})")

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("False Positive Rate (FPR)", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax2.set_ylabel("True Positive Rate / Hit Rate (1 - FNR)", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax2.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. ROC Curves & SDT Sensitivity (d')", fontsize=10.3, fontweight="bold", color=navy, pad=26)
    ax2.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle(f"PhenoCast Signal Detection (SDT) & FP/FN Reduction Analysis [{threshold_desc}]",
                 fontsize=11.4, fontweight="bold", color=navy, y=0.99)
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.22, right=0.98)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="PhenoCast SDT & FP/FN Reduction Analysis")
    parser.add_argument("--predictions-csv", required=True, help="Path to test_predictions.csv or predictions.csv")
    parser.add_argument("--output-dir", required=True, help="Output directory for CSV & PNG")
    parser.add_argument("--threshold-mode", choices=["absolute", "personal_sd"], default="absolute")
    parser.add_argument("--threshold-value", type=float, default=3.5)
    parser.add_argument("--criterion-shift", type=float, default=0.0)
    parser.add_argument("--baseline-model", default=None)
    args = parser.parse_args()

    res = compute_sdt_fp_fn_analysis(
        args.predictions_csv,
        output_dir=args.output_dir,
        threshold_mode=args.threshold_mode,
        threshold_value=args.threshold_value,
        criterion_shift=args.criterion_shift,
        baseline_model=args.baseline_model,
    )
    print(res["summary_df"].to_string(index=False))
    print(f"Saved CSV: {res['csv_path']}")
    print(f"Saved Chart: {res['chart_path']}")


if __name__ == "__main__":
    main()