"""
Phase 13: Unseen-Participant (Leave-n-Participants-Out / Group K-Fold)
Cold-Start Online Learning Curve for PhenoStress.

Evaluates how models generalize to brand-new, unseen students (0 days of history)
and how rapidly Weighted Geometric Hybrid Gate v2 adapts as 1, 2, 3, 4+ weeks of
personal history accumulate—directly analogous to Figure 4 in Luo et al. (2024)
(Scientific Reports) and Leave-n-Participants-Out in Meegahapola et al. (2022).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phenostress.analysis.statistical_inference import cluster_bootstrap_ci, paired_wilcoxon_holm
from phenostress.contracts.models import ColumnMapping, HybridConfig, StudyConfig
from phenostress.data.importer import import_dataset
from phenostress.features.builder import build_features
from phenostress.modeling.baselines import fit_population_ridge
from phenostress.modeling.hybrid import compute_personal_residual_history
from phenostress.modeling.geometric_gate_benchmark import (
    WeightedGeometricGateConfig,
    compute_causal_quality_index,
    compute_causal_relative_reliability,
    compute_history_sufficiency,
    compute_weighted_geometric_gate,
    slice_protocol_window,
)
from phenostress.modeling.sequence_models import (
    SequenceModelConfig,
    build_causal_sequences,
    train_and_predict_sequence_model,
)


COLD_START_BINS: list[tuple[str, float, float]] = [
    ("0d (Cold-Start)", -0.5, 0.5),
    ("1-7d (Wk 1)", 0.5, 7.5),
    ("8-14d (Wk 2)", 7.5, 14.5),
    ("15-21d (Wk 3)", 14.5, 21.5),
    ("22-28d (Wk 4)", 21.5, 28.5),
    (">28d (Warm)", 28.5, float("inf")),
]


def assign_participant_folds(
    participant_ids: Sequence[str],
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, int]:
    """Deterministically assign unique participants to K disjoint folds."""
    unique_pids = sorted({str(p).strip() for p in participant_ids if pd.notna(p)})
    if len(unique_pids) < 2:
        raise ValueError("Need at least 2 unique participants for unseen-participant evaluation.")
    k = min(max(2, n_folds), len(unique_pids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_pids))
    return {unique_pids[idx]: int(rank % k) for rank, idx in enumerate(perm)}


def _compute_prior_observed_stress_count(df: pd.DataFrame) -> np.ndarray:
    """
    Strictly causal count of prior observed stress days for each participant strictly
    BEFORE the current row (0 on the participant's very first observed stress day).
    """
    counts = np.zeros(len(df), dtype=float)
    obs = df["observed_target"].notna().to_numpy()
    dates = pd.to_datetime(df["origin_date"], format="%Y-%m-%d").to_numpy()
    for _, idx_arr in df.groupby("participant_id", sort=False).indices.items():
        order = np.argsort(dates[idx_arr], kind="mergesort")
        p_idx = idx_arr[order]
        prior = 0
        for gi in p_idx:
            counts[gi] = float(prior)
            if obs[gi]:
                prior += 1
    return counts


def _assign_cold_start_bin(prior_days: np.ndarray) -> np.ndarray:
    labels = np.full(len(prior_days), "", dtype=object)
    for label, lo, hi in COLD_START_BINS:
        mask = (prior_days > lo) & (prior_days <= hi)
        labels[mask] = label
    return labels


def run_cold_start_curve(
    daily_df: pd.DataFrame,
    output_dir: str | Path,
    *,
    n_folds: int = 5,
    window_days: int | None = None,
    lookback_days: int = 7,
    max_epochs: int = 15,
    ridge_alpha: float = 10.0,
    include_lstm: bool = True,
    include_transformer: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """
    Run Leave-n-Participants-Out (Group K-Fold) online cold-start evaluation.

    For every fold k:
      - Backbones (Ridge, Compact LSTM, Compact Transformer) are trained ONLY on
        the training participants (zero leakage from held-out unseen students).
      - On held-out unseen students, predictions are generated sequentially with
        strictly causal personal residuals and Weighted Geometric Hybrid Gate v2.
      - Performance (Participant-Macro MAE + 95% Cluster Bootstrap CI) and mean
        gate weight (alpha) are aggregated across progressive enrollment bins:
        0d (Cold-Start), 1-7d, 8-14d, 15-21d, 22-28d, and >28d.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sliced = slice_protocol_window(daily_df, window_days=window_days)
    scfg = StudyConfig(study_id="phase13_cold_start_curve", data_mode="real", seed=seed)
    imp = import_dataset(
        source=sliced,
        mapping=ColumnMapping(
            participant_id="participant_id",
            date="date",
            stress="stress",
            quality_coverage="quality_coverage",
            received_at=None,
        ),
        study_config=scfg,
    )
    if imp.dataset is None:
        raise RuntimeError(f"Error importing dataset: {imp.errors}")

    fset = build_features(imp.dataset)
    if fset.table is None:
        raise RuntimeError(f"Error building features: {fset.errors}")

    df = fset.table.copy().reset_index(drop=True)
    feats = [c for c in fset.feature_columns if c != "feature_coverage"]
    y_all = df["observed_target"].to_numpy(dtype=float)
    valid_target = np.isfinite(y_all)

    # Strictly causal prior observed stress day count per student (0 on day 1 = true Cold-Start)
    prior_days_all = _compute_prior_observed_stress_count(df)
    df["prior_stress_days"] = prior_days_all
    df["cold_start_bin"] = _assign_cold_start_bin(prior_days_all)

    # Causal gate signals that depend only on student's own past observations
    gate_cfg = WeightedGeometricGateConfig()
    # Allow Gate v2 to engage smoothly as soon as >=1 prior error exists so Week 1 adaptation is visible
    hcfg_gate = HybridConfig(min_personal_errors=1)
    q_all = compute_causal_quality_index(df, window_days=gate_cfg.quality_window_days)
    h_all = compute_history_sufficiency(prior_days_all, tau_days=gate_cfg.tau_days)

    pid_to_fold = assign_participant_folds(df["participant_id"].tolist(), n_folds=n_folds, seed=seed)
    folds_arr = df["participant_id"].astype("string").str.strip().map(pid_to_fold).to_numpy(dtype=int)
    unique_folds = sorted(set(pid_to_fold.values()))

    # Pre-allocate out-of-fold unseen-participant prediction arrays
    n_rows = len(df)
    preds_map: dict[str, np.ndarray] = {
        "Population_Ridge (Unseen)": np.full(n_rows, np.nan, dtype=float),
        "Naive_Personal_Ridge (alpha=1)": np.full(n_rows, np.nan, dtype=float),
        "Ridge + Hybrid_Geometric_Gate_v2": np.full(n_rows, np.nan, dtype=float),
    }
    alphas_map: dict[str, np.ndarray] = {
        "Ridge + Hybrid_Geometric_Gate_v2": np.full(n_rows, np.nan, dtype=float),
    }
    if include_lstm:
        preds_map["Compact_LSTM (Unseen)"] = np.full(n_rows, np.nan, dtype=float)
        preds_map["LSTM + Hybrid_Geometric_Gate_v2"] = np.full(n_rows, np.nan, dtype=float)
        alphas_map["LSTM + Hybrid_Geometric_Gate_v2"] = np.full(n_rows, np.nan, dtype=float)
    if include_transformer:
        preds_map["Compact_Transformer (Unseen)"] = np.full(n_rows, np.nan, dtype=float)
        preds_map["Transformer + Hybrid_Geometric_Gate_v2"] = np.full(n_rows, np.nan, dtype=float)
        alphas_map["Transformer + Hybrid_Geometric_Gate_v2"] = np.full(n_rows, np.nan, dtype=float)

    seq_cfg = SequenceModelConfig(
        lookback_days=lookback_days,
        max_epochs=max_epochs,
        patience=5,
        seed=seed,
    )

    def _apply_unseen_gate(
        sub_df: pd.DataFrame,
        base_preds: np.ndarray,
        h_sub: np.ndarray,
        q_sub: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        delta, _ = compute_personal_residual_history(sub_df, base_preds, hcfg_gate)
        r_eff = compute_causal_relative_reliability(
            sub_df,
            base_preds,
            delta,
            ewma_lambda=gate_cfg.ewma_lambda,
            min_personal_errors=hcfg_gate.min_personal_errors,
            eps=gate_cfg.eps,
        )
        alpha = compute_weighted_geometric_gate(h_sub, r_eff, q_sub, gate_cfg)
        # Strict cold-start guarantee: when prior_stress_days == 0, alpha == 0.0 and delta == 0.0
        zero_mask = sub_df["prior_stress_days"].to_numpy(dtype=float) <= 0.0
        alpha = np.where(zero_mask, 0.0, alpha)
        gated_preds = base_preds + alpha * delta
        naive_preds = base_preds + np.where(zero_mask, 0.0, 1.0) * delta
        return gated_preds, naive_preds, alpha

    for fold_id in unique_folds:
        print(f"[Cold-Start LOSO] Fold {fold_id + 1}/{len(unique_folds)}...", flush=True)
        is_test_p = folds_arr == fold_id
        is_train_p = ~is_test_p

        # Internal 85/15 participant split inside training fold for early stopping (zero leakage from test fold)
        train_pids = sorted(df.loc[is_train_p, "participant_id"].astype("string").str.strip().unique().tolist())
        n_val_p = max(1, int(round(0.15 * len(train_pids))))
        val_pids_set = set(train_pids[-n_val_p:])
        is_inner_val = is_train_p & df["participant_id"].astype("string").str.strip().isin(val_pids_set).to_numpy()
        is_inner_tr = is_train_p & (~is_inner_val)

        tr_mask = is_train_p & valid_target
        inner_tr_mask = is_inner_tr & valid_target
        inner_val_mask = is_inner_val & valid_target
        test_idx = np.where(is_test_p)[0]

        sub_test_df = df.iloc[test_idx].reset_index(drop=True)
        h_sub = h_all[test_idx]
        q_sub = q_all[test_idx]

        # 1) Ridge backbone (trained strictly on training participants)
        ridge_model = fit_population_ridge(df.loc[tr_mask], feats, ridge_alpha=ridge_alpha)
        ridge_test = ridge_model.predict(sub_test_df[feats].to_numpy(dtype=float))
        ridge_gated, ridge_naive, ridge_alpha_vec = _apply_unseen_gate(sub_test_df, ridge_test, h_sub, q_sub)

        preds_map["Population_Ridge (Unseen)"][test_idx] = ridge_test
        preds_map["Naive_Personal_Ridge (alpha=1)"][test_idx] = ridge_naive
        preds_map["Ridge + Hybrid_Geometric_Gate_v2"][test_idx] = ridge_gated
        alphas_map["Ridge + Hybrid_Geometric_Gate_v2"][test_idx] = ridge_alpha_vec

        # 2) Deep Sequence backbones (scaler & weights fitted strictly on training participants)
        if include_lstm or include_transformer:
            seq_all, _ = build_causal_sequences(
                df, feature_columns=feats, lookback_days=lookback_days, fit_mask=tr_mask
            )
            if include_lstm:
                lstm_all, _ = train_and_predict_sequence_model(
                    "lstm", seq_all, y_all, inner_tr_mask, inner_val_mask, seq_cfg
                )
                lstm_test = lstm_all[test_idx]
                lstm_gated, _, lstm_alpha_vec = _apply_unseen_gate(sub_test_df, lstm_test, h_sub, q_sub)
                preds_map["Compact_LSTM (Unseen)"][test_idx] = lstm_test
                preds_map["LSTM + Hybrid_Geometric_Gate_v2"][test_idx] = lstm_gated
                alphas_map["LSTM + Hybrid_Geometric_Gate_v2"][test_idx] = lstm_alpha_vec

            if include_transformer:
                trans_all, _ = train_and_predict_sequence_model(
                    "transformer", seq_all, y_all, inner_tr_mask, inner_val_mask, seq_cfg
                )
                trans_test = trans_all[test_idx]
                trans_gated, _, trans_alpha_vec = _apply_unseen_gate(sub_test_df, trans_test, h_sub, q_sub)
                preds_map["Compact_Transformer (Unseen)"][test_idx] = trans_test
                preds_map["Transformer + Hybrid_Geometric_Gate_v2"][test_idx] = trans_gated
                alphas_map["Transformer + Hybrid_Geometric_Gate_v2"][test_idx] = trans_alpha_vec

    # Build unseen-participant evaluation table (valid target rows only)
    eval_df = df.loc[valid_target, ["participant_id", "origin_date", "target_date", "observed_target", "prior_stress_days", "cold_start_bin"]].copy()
    model_names = list(preds_map.keys())
    for m in model_names:
        eval_df[m] = preds_map[m][valid_target]
    for m, avec in alphas_map.items():
        eval_df[f"alpha__{m}"] = avec[valid_target]

    eval_df.to_csv(out_dir / "cold_start_unseen_predictions.csv", index=False, encoding="utf-8-sig")

    # Aggregate Participant-Macro MAE + 95% Cluster Bootstrap CI per warm-up bin
    curve_rows = []
    for bin_label, _, _ in COLD_START_BINS:
        sub = eval_df[eval_df["cold_start_bin"] == bin_label]
        if len(sub) == 0:
            continue
        ci_bin = cluster_bootstrap_ci(
            sub, model_names, n_boot=n_boot, ci_level=0.95, seed=seed
        )
        for _, r in ci_bin.iterrows():
            m_name = str(r["model"])
            alpha_col = f"alpha__{m_name}"
            mean_alpha = float(sub[alpha_col].mean()) if alpha_col in sub.columns else 0.0
            curve_rows.append(
                {
                    "cold_start_bin": bin_label,
                    "model": m_name,
                    "n_participants": int(r["n_participants"]),
                    "n_test_rows": int(r["n_test_rows"]),
                    "participant_macro_mae": float(r["participant_macro_mae"]),
                    "macro_mae_ci_low": float(r["macro_mae_ci_low"]),
                    "macro_mae_ci_high": float(r["macro_mae_ci_high"]),
                    "overall_rmse": float(r["overall_rmse"]),
                    "mean_alpha": mean_alpha,
                }
            )

    curve_df = pd.DataFrame(curve_rows)
    curve_df.to_csv(out_dir / "cold_start_curve_metrics.csv", index=False, encoding="utf-8-sig")

    # Overall unseen-participant summary + Paired Wilcoxon (Holm-Bonferroni)
    overall_ci = cluster_bootstrap_ci(eval_df, model_names, n_boot=n_boot, ci_level=0.95, seed=seed)
    overall_ci.to_csv(out_dir / "cold_start_overall_ci.csv", index=False, encoding="utf-8-sig")
    best_model = str(overall_ci.loc[0, "model"]) if len(overall_ci) > 0 else None
    wilcoxon_df = (
        paired_wilcoxon_holm(eval_df, model_names, reference_model=best_model)
        if best_model is not None
        else pd.DataFrame()
    )
    wilcoxon_df.to_csv(out_dir / "cold_start_wilcoxon_holm.csv", index=False, encoding="utf-8-sig")

    # Personalization Break-Even Curve (Delta MAE vs. Population Baseline per tenure bin)
    baseline_name = next((m for m in model_names if str(m).startswith("Population_Ridge")), model_names[0])
    break_even_df = compute_personalization_break_even(
        eval_df,
        model_names,
        baseline_model=baseline_name,
        n_boot=n_boot,
        seed=seed,
    )
    break_even_df.to_csv(out_dir / "personalization_break_even.csv", index=False, encoding="utf-8-sig")

    # Plot 300-DPI Publication-Grade Cold-Start Online Learning Curve & Break-Even Curve
    _plot_cold_start_curve(curve_df, out_dir / "cold_start_learning_curve.png", window_days=window_days)
    _plot_break_even_curve(break_even_df, out_dir / "personalization_break_even_curve.png", window_days=window_days)

    return {
        "curve_metrics": curve_df,
        "overall_ci": overall_ci,
        "wilcoxon_holm": wilcoxon_df,
        "break_even": break_even_df,
    }



def compute_personalization_break_even(
    eval_df: pd.DataFrame,
    model_names: Sequence[str],
    *,
    baseline_model: str = "Population_Ridge",
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Compute the Personalization Break-Even Curve across unseen-participant tenure bins.
    For each model m and tenure bin b, computes per-participant paired error difference:
        delta_mae_i = MAE(model m, student i, bin b) - MAE(baseline, student i, bin b)
    Negative delta_mae indicates personalization outperforms the population baseline.
    Returns 95% participant-level cluster bootstrap CI, % students improved, paired
    Wilcoxon signed-rank p-value, and earliest statistically significant break-even bin.
    """
    from scipy.stats import wilcoxon

    target_col = "observed_target" if "observed_target" in eval_df.columns else "y_true"
    if target_col not in eval_df.columns:
        return pd.DataFrame()

    base_col = baseline_model if baseline_model in eval_df.columns else f"pred__{baseline_model}"
    if base_col not in eval_df.columns:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for m_name in model_names:
        if m_name == baseline_model:
            continue
        m_col = m_name if m_name in eval_df.columns else f"pred__{m_name}"
        if m_col not in eval_df.columns:
            continue
        alpha_col = f"alpha__{m_name}"
        break_even_found: str | None = None

        for bin_label, _, _ in COLD_START_BINS:
            sub = eval_df[eval_df["cold_start_bin"] == bin_label]
            if len(sub) == 0:
                continue

            valid = sub[["participant_id", target_col, base_col, m_col]].dropna()
            if len(valid) == 0:
                continue

            valid = valid.copy()
            valid["err_base"] = np.abs(valid[target_col].to_numpy(float) - valid[base_col].to_numpy(float))
            valid["err_mod"] = np.abs(valid[target_col].to_numpy(float) - valid[m_col].to_numpy(float))

            per_p = valid.groupby("participant_id", sort=True)[["err_base", "err_mod"]].mean()
            diffs = (per_p["err_mod"] - per_p["err_base"]).to_numpy(dtype=float)
            n_p = len(diffs)
            if n_p == 0:
                continue

            mean_delta = float(np.mean(diffs))
            pct_improved = float(np.mean(diffs < -1e-12) * 100.0)
            mean_alpha = float(sub[alpha_col].mean()) if alpha_col in sub.columns else 0.0

            if n_p >= 2 and np.any(np.abs(diffs) > 1e-12):
                idx = rng.integers(0, n_p, size=(max(100, int(n_boot)), n_p))
                boot_means = diffs[idx].mean(axis=1)
                ci_low = float(np.quantile(boot_means, 0.025))
                ci_high = float(np.quantile(boot_means, 0.975))
                try:
                    _, p_val = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
                    p_val = float(p_val)
                except Exception:
                    p_val = 1.0
            else:
                ci_low = mean_delta
                ci_high = mean_delta
                p_val = 1.0

            is_sig_gain = bool(mean_delta < 0.0 and ci_high < 0.0)
            if is_sig_gain and break_even_found is None:
                break_even_found = bin_label

            rows.append(
                {
                    "model": m_name,
                    "baseline_model": baseline_model,
                    "cold_start_bin": bin_label,
                    "n_participants": int(n_p),
                    "mean_alpha": mean_alpha,
                    "delta_mae_mean": mean_delta,
                    "delta_mae_ci_low": ci_low,
                    "delta_mae_ci_high": ci_high,
                    "pct_students_improved": pct_improved,
                    "wilcoxon_p": p_val,
                    "is_significant_gain": is_sig_gain,
                    "break_even_bin": break_even_found or "",
                }
            )

    return pd.DataFrame(rows)


def _plot_break_even_curve(
    break_even_df: pd.DataFrame,
    save_path: Path,
    *,
    window_days: int | None = None,
) -> None:
    """Plot 300-DPI Personalization Break-Even Curve (Delta MAE vs. Population Baseline)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(break_even_df) == 0:
        return

    bin_order = [b[0] for b in COLD_START_BINS if b[0] in set(break_even_df["cold_start_bin"])]
    if not bin_order:
        return
    x_pos = np.arange(len(bin_order))

    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=300)
    ax.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.4, label="Population Baseline (ΔMAE = 0)")

    palette = ["#0284C7", "#059669", "#7C3AED", "#D97706", "#DC2626"]
    gated_models = [m for m in break_even_df["model"].unique() if "Gate" in str(m)]
    plot_models = gated_models if gated_models else list(break_even_df["model"].unique())[:4]

    ymins, ymaxs = [0.0], [0.0]
    for i, m_name in enumerate(plot_models):
        sub = break_even_df[break_even_df["model"] == m_name].set_index("cold_start_bin")
        ys = [float(sub.loc[b, "delta_mae_mean"]) if b in sub.index else np.nan for b in bin_order]
        lo = [float(sub.loc[b, "delta_mae_ci_low"]) if b in sub.index else np.nan for b in bin_order]
        hi = [float(sub.loc[b, "delta_mae_ci_high"]) if b in sub.index else np.nan for b in bin_order]
        ymins.extend([v for v in lo if not np.isnan(v)])
        ymaxs.extend([v for v in hi if not np.isnan(v)])

        color = palette[i % len(palette)]
        clean_lbl = str(m_name).replace("_v2", "").replace("_", " ")
        ax.plot(x_pos, ys, marker="o", linewidth=2.3, color=color, label=clean_lbl)
        ax.fill_between(x_pos, lo, hi, color=color, alpha=0.14)

        # Annotate earliest statistically significant break-even bin
        sig_bins = [b for b in bin_order if b in sub.index and bool(sub.loc[b, "is_significant_gain"])]
        if sig_bins:
            be_idx = bin_order.index(sig_bins[0])
            ax.scatter([be_idx], [ys[be_idx]], s=95, facecolor="white", edgecolor=color, linewidth=2.5, zorder=5)

    y_min = min(ymins) - 0.02
    y_max = max(ymaxs) + 0.02
    ax.axhspan(y_min, 0.0, color="#10B981", alpha=0.06)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(bin_order, fontsize=10)
    ax.set_xlabel("Unseen Student Observation Tenure (Prior Observed Days)", fontsize=11, fontweight="bold")
    ax.set_ylabel("ΔMAE (Personalized − Population Ridge) [Lower is Better]", fontsize=10.5, fontweight="bold")
    horizon_lbl = f"{window_days}-Day Window" if window_days else "Full Multi-Year Horizon"
    ax.set_title(f"Personalization Break-Even Curve ({horizon_lbl}, 95% Cluster Bootstrap CI)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower left")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_cold_start_curve(
    curve_df: pd.DataFrame,
    save_path: Path,
    *,
    window_days: int | None = None,
) -> None:
    bin_order = [b[0] for b in COLD_START_BINS if b[0] in set(curve_df["cold_start_bin"])]
    if not bin_order:
        return

    style_map = {
        "Population_Ridge (Unseen)": ("#64748b", "--", "o"),
        "Naive_Personal_Ridge (alpha=1)": ("#dc2626", ":", "x"),
        "Ridge + Hybrid_Geometric_Gate_v2": ("#0284c7", "-.", "s"),
        "Compact_LSTM (Unseen)": ("#7c3aed", "--", "^"),
        "LSTM + Hybrid_Geometric_Gate_v2": ("#0f766e", "-", "D"),
        "Compact_Transformer (Unseen)": ("#d97706", "--", "v"),
        "Transformer + Hybrid_Geometric_Gate_v2": ("#1e3a5f", "-", "P"),
    }

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.2, 6.2), dpi=300, sharex=True, gridspec_kw={"height_ratios": [3.0, 1.1]}
    )
    x = np.arange(len(bin_order))

    for model_name in curve_df["model"].unique():
        sub = curve_df[curve_df["model"] == model_name].set_index("cold_start_bin").reindex(bin_order)
        y = sub["participant_macro_mae"].to_numpy(dtype=float)
        lo = sub["macro_mae_ci_low"].to_numpy(dtype=float)
        hi = sub["macro_mae_ci_high"].to_numpy(dtype=float)
        color, ls, marker = style_map.get(model_name, ("#334155", "-", "o"))
        lw = 2.2 if "Hybrid_Geometric_Gate_v2" in model_name else 1.4
        ax1.plot(x, y, label=str(model_name).replace("_v2", "").replace("_", " "), color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=5.5)
        if "Hybrid_Geometric_Gate_v2" in model_name or model_name == "Population_Ridge (Unseen)":
            ax1.fill_between(x, lo, hi, color=color, alpha=0.10)

        if "Hybrid_Geometric_Gate_v2" in model_name:
            alpha_vals = sub["mean_alpha"].to_numpy(dtype=float)
            ax2.plot(x, alpha_vals, label=str(model_name).replace("_v2", "").replace("_", " "), color=color, marker=marker, linewidth=1.8, markersize=5.0)

    suffix = f" ({window_days}-Day Window)" if window_days else " (Full Multi-Year Cohort)"
    ax1.set_title(f"Unseen-Participant Cold-Start Online Learning Curve{suffix}", fontweight="bold", fontsize=11)
    ax1.set_ylabel("Participant-Macro MAE ± 95% CI\n(Lower is Better)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9)

    ax2.set_ylabel("Mean Gate α", fontweight="bold")
    ax2.set_xlabel("Unseen Student Enrollment History (Observed Prior Stress Days)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bin_order, fontsize=8.8)
    ax2.set_ylim(-0.03, 0.85)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Phase 13: Unseen-Participant (Group K-Fold) Cold-Start Online Learning Curve"
    )
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--window-days", type=int, default=0, help="0 for full multi-year timeline")
    parser.add_argument("--lookback-days", type=int, default=7)
    parser.add_argument("--max-epochs", type=int, default=15)
    parser.add_argument("--no-transformer", action="store_true", help="Skip Transformer for faster CPU runs")
    parser.add_argument("--no-lstm", action="store_true", help="Skip LSTM (Ridge-only fast check)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    df = pd.read_csv(
        args.input_csv,
        dtype={"participant_id": "string", "date": "string"},
        encoding="utf-8-sig",
    )
    win = args.window_days if (args.window_days is not None and args.window_days > 0) else None
    res = run_cold_start_curve(
        df,
        output_dir=args.output_dir,
        n_folds=args.n_folds,
        window_days=win,
        lookback_days=args.lookback_days,
        max_epochs=args.max_epochs,
        include_lstm=not args.no_lstm,
        include_transformer=not args.no_transformer,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    print("\n=== Phase 13: Unseen-Participant Cold-Start Curve (Macro MAE by History Bin) ===")
    piv = res["curve_metrics"].pivot(index="model", columns="cold_start_bin", values="participant_macro_mae")
    cols_ordered = [b[0] for b in COLD_START_BINS if b[0] in piv.columns]
    print(piv[cols_ordered].round(4).to_string())

    print("\n=== Phase 13: Mean Adaptive Gate Weight (alpha) by History Bin ===")
    gated_df = res["curve_metrics"][res["curve_metrics"]["model"].str.contains("Hybrid_Geometric_Gate_v2")]
    if len(gated_df) > 0:
        piv_a = gated_df.pivot(index="model", columns="cold_start_bin", values="mean_alpha")
        print(piv_a[cols_ordered].round(4).to_string())

    if "break_even" in res and len(res["break_even"]) > 0:
        print("\n=== Phase 13: Personalization Break-Even Curve (Delta MAE vs. Population_Ridge) ===")
        be_piv = res["break_even"].pivot(index="model", columns="cold_start_bin", values="delta_mae_mean")
        be_cols = [b[0] for b in COLD_START_BINS if b[0] in be_piv.columns]
        print(be_piv[be_cols].round(4).to_string())

    print("\n=== Phase 13: Overall Unseen-Participant 95% Cluster Bootstrap CI ===")
    print(
        res["overall_ci"][
            ["model", "n_participants", "participant_macro_mae", "macro_mae_ci_low", "macro_mae_ci_high", "overall_rmse"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()