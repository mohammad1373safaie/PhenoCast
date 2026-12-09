from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_BEHAVIORAL_COLS: tuple[str, ...] = (
    "feature_home_dorm_dur_h",
    "feature_study_dur_h",
    "feature_loc_dist",
    "feature_loc_visits",
    "feature_act_still_ratio",
    "feature_walking_min",
    "feature_steps",
    "feature_unlock_num",
    "feature_unlock_min",
    "feature_night_unlock_num",
    "feature_night_unlock_min",
    "feature_sleep_hours",
    "feature_fpp_focused_study",
    "feature_fpp_circadian_delay",
)


def _prepare_sorted_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["participant_id"] = out["participant_id"].astype("string").str.strip()
    out["_dt"] = pd.to_datetime(out["date"], format="%Y-%m-%d", errors="coerce")
    out = out.dropna(subset=["participant_id", "_dt"])
    out = out.sort_values(["participant_id", "_dt"], ignore_index=True)
    min_dt = out.groupby("participant_id")["_dt"].transform("min")
    out["study_day"] = (out["_dt"] - min_dt).dt.days.astype(int)
    return out


def compute_explanatory_decomposition(
    df: pd.DataFrame,
    variables: Sequence[str],
) -> pd.DataFrame:
    """
    Explanatory Mode (Hypotheses 1-3):
    Decompose each time-varying variable X_{i,t} into orthogonal:
      - Between-person personal mean: X_between_i = mean_t(X_{i,t})
      - Within-person deviation:      X_within_{i,t} = X_{i,t} - X_between_i

    NOTE: Uses full-period participant means strictly for explanatory/multilevel
    analysis (NOT for next-day forecasting, where causal baselines must be used).
    """
    out = _prepare_sorted_frame(df)
    for col in variables:
        if col not in out.columns:
            continue
        vals = pd.to_numeric(out[col], errors="coerce")
        out[col] = vals
        p_mean = vals.groupby(out["participant_id"]).transform("mean")
        out[f"{col}__between"] = p_mean
        out[f"{col}__within"] = vals - p_mean
    return out


def compute_causal_predictive_baselines(
    df: pd.DataFrame,
    variables: Sequence[str],
    min_periods: int = 3,
) -> pd.DataFrame:
    """
    Predictive Mode (Hypotheses 4-5):
    Compute strictly causal expanding personal baselines using ONLY observations
    up to and including day t (never using day t+1 or later):
      - {var}__causal_baseline: expanding mean of participant i up to day t
      - {var}__causal_dev:      X_{i,t} - expanding_mean_{i, 1:t}
    """
    out = _prepare_sorted_frame(df)
    for col in variables:
        if col not in out.columns:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
        baseline = (
            out.groupby("participant_id", sort=False)[col]
            .apply(lambda s: s.expanding(min_periods=min_periods).mean())
            .reset_index(level=0, drop=True)
        )
        out[f"{col}__causal_baseline"] = baseline
        out[f"{col}__causal_dev"] = out[col] - baseline
    return out


def _compute_icc_oneway(series: pd.Series, groups: pd.Series) -> tuple[float, float, float]:
    """
    Compute one-way random-effects ICC(1) = var_between / (var_between + var_within)
    using unbalanced ANOVA variance components.
    Returns (icc, between_sd, within_sd).
    """
    valid = pd.DataFrame({"y": pd.to_numeric(series, errors="coerce"), "g": groups}).dropna()
    if valid.empty:
        return float("nan"), float("nan"), float("nan")

    group_stats = valid.groupby("g")["y"].agg(["count", "mean", "var"])
    group_stats = group_stats[group_stats["count"] >= 2]
    k = len(group_stats)
    if k < 2:
        return float("nan"), float("nan"), float("nan")

    n_total = float(group_stats["count"].sum())
    grand_mean = float(valid.loc[valid["g"].isin(group_stats.index), "y"].mean())

    ss_between = float(np.sum(group_stats["count"] * (group_stats["mean"] - grand_mean) ** 2))
    ss_within = float(np.sum((group_stats["count"] - 1.0) * group_stats["var"].fillna(0.0)))

    df_between = k - 1.0
    df_within = n_total - k
    if df_between <= 0 or df_within <= 0:
        return float("nan"), float("nan"), float("nan")

    ms_between = ss_between / df_between
    ms_within = ss_within / df_within

    sum_n_sq = float(np.sum(group_stats["count"] ** 2))
    n0 = (n_total - (sum_n_sq / n_total)) / df_between

    var_within = max(0.0, ms_within)
    var_between = max(0.0, (ms_between - ms_within) / n0) if n0 > 0 else 0.0
    total_var = var_between + var_within
    icc = float(var_between / total_var) if total_var > 0 else float("nan")
    return icc, float(np.sqrt(var_between)), float(np.sqrt(var_within))


def _compute_mean_rmssd(df_sorted: pd.DataFrame, col: str) -> float:
    """Mean per-participant Root Mean Square of Successive Differences (instability index)."""
    rmssds: list[float] = []
    for _, grp in df_sorted.groupby("participant_id", sort=False):
        vals = pd.to_numeric(grp[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) >= 3:
            diffs = np.diff(vals)
            rmssds.append(float(np.sqrt(np.mean(diffs**2))))
    return float(np.mean(rmssds)) if rmssds else float("nan")


def compute_kinematics_summary(
    df: pd.DataFrame,
    target_col: str = "stress",
    behavioral_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Compute longitudinal kinematics and within- vs. between-person correlation summary
    for the target construct and all available behavioral indicators.
    """
    available_beh = [
        c
        for c in (behavioral_cols or DEFAULT_BEHAVIORAL_COLS)
        if c in df.columns and c != target_col
    ]
    all_vars = [target_col, *available_beh]
    decomp = compute_explanatory_decomposition(df, all_vars)

    # Person-level averages for between-person correlations
    person_means = decomp.groupby("participant_id")[all_vars].mean()

    rows: list[dict[str, float | int | str]] = []
    for var in all_vars:
        vals = pd.to_numeric(decomp[var], errors="coerce")
        valid_mask = vals.notna()
        n_valid = int(valid_mask.sum())
        n_part = int(decomp.loc[valid_mask, "participant_id"].nunique())

        icc, between_sd, within_sd = _compute_icc_oneway(vals, decomp["participant_id"])
        mean_rmssd = _compute_mean_rmssd(decomp, var)

        if var == target_col:
            r_between = 1.0
            r_within = 1.0
        else:
            # Between-person correlation across participant personal means
            b_pair = person_means[[target_col, var]].dropna()
            r_between = (
                float(b_pair[target_col].corr(b_pair[var]))
                if len(b_pair) >= 3 and b_pair[var].std() > 0 and b_pair[target_col].std() > 0
                else float("nan")
            )
            # Within-person correlation across person-centered daily deviations
            w_pair = decomp[[f"{target_col}__within", f"{var}__within"]].dropna()
            r_within = (
                float(w_pair[f"{target_col}__within"].corr(w_pair[f"{var}__within"]))
                if len(w_pair) >= 5
                and w_pair[f"{var}__within"].std() > 0
                and w_pair[f"{target_col}__within"].std() > 0
                else float("nan")
            )

        rows.append(
            {
                "variable": var,
                "n_participants": n_part,
                "n_valid_days": n_valid,
                "grand_mean": float(vals.mean()) if n_valid > 0 else float("nan"),
                "between_sd": between_sd,
                "within_sd": within_sd,
                "icc": icc,
                "mean_rmssd": mean_rmssd,
                "r_between_with_target": r_between,
                "r_within_with_target": r_within,
            }
        )

    return pd.DataFrame(rows)


def plot_kinematics_figures(
    df: pd.DataFrame,
    output_dir: str | Path,
    target_col: str = "stress",
    behavioral_cols: Sequence[str] | None = None,
    max_days: int = 70,
    sample_individuals: int = 12,
) -> dict[str, Path]:
    """
    Generate publication-ready (300 DPI) kinematics and within/between diagnostic charts:
      1. kinematics_trajectories.png
      2. within_vs_between_correlations.png
      3. individual_baseline_deviations.png
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = compute_kinematics_summary(df, target_col=target_col, behavioral_cols=behavioral_cols)
    available_beh = [c for c in summary_df["variable"].tolist() if c != target_col]
    decomp = compute_explanatory_decomposition(df, [target_col, *available_beh])

    saved: dict[str, Path] = {}

    # 1) Spaghetti + Group Mean Trajectory (over study_day)
    traj_df = decomp[(decomp["study_day"] <= max_days) & decomp[target_col].notna()].copy()
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    top_pids = (
        traj_df["participant_id"].value_counts().head(sample_individuals).index.tolist()
    )
    for pid in top_pids:
        sub = traj_df[traj_df["participant_id"] == pid].sort_values("study_day")
        ax.plot(sub["study_day"], sub[target_col], color="#94a3b8", alpha=0.35, linewidth=0.9)

    daily_agg = (
        traj_df.groupby("study_day")[target_col]
        .agg(["mean", "count", "std"])
        .reset_index()
    )
    daily_agg = daily_agg[daily_agg["count"] >= 3]
    if not daily_agg.empty:
        se = daily_agg["std"].fillna(0.0) / np.sqrt(daily_agg["count"])
        ci = 1.96 * se
        ax.plot(
            daily_agg["study_day"],
            daily_agg["mean"],
            color="#1d4ed8",
            linewidth=2.3,
            label="Group Mean Trajectory",
        )
        ax.fill_between(
            daily_agg["study_day"],
            daily_agg["mean"] - ci,
            daily_agg["mean"] + ci,
            color="#3b82f6",
            alpha=0.20,
            label="95% CI",
        )

    ax.set_title(f"Longitudinal Kinematics of Daily {target_col.title()} (First {max_days} Days)")
    ax.set_xlabel("Relative Study Day")
    ax.set_ylabel(target_col.title())
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    p1 = out_dir / "kinematics_trajectories.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved["kinematics_trajectories"] = p1

    # 2) Within-Person vs. Between-Person Correlations with Target
    corr_df = summary_df[summary_df["variable"] != target_col].dropna(
        subset=["r_between_with_target", "r_within_with_target"], how="all"
    )
    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.42 * len(corr_df) + 1.5)), dpi=300)
    if not corr_df.empty:
        corr_df = corr_df.assign(
            _abs_w=corr_df["r_within_with_target"].abs().fillna(0.0)
        ).sort_values("_abs_w", ascending=True)
        y_pos = np.arange(len(corr_df))
        height = 0.36
        labels = [v.replace("feature_", "") for v in corr_df["variable"]]
        ax.barh(
            y_pos + height / 2,
            corr_df["r_within_with_target"].fillna(0.0),
            height=height,
            color="#0f766e",
            label="Within-Person (Deviation from Personal Baseline)",
        )
        ax.barh(
            y_pos - height / 2,
            corr_df["r_between_with_target"].fillna(0.0),
            height=height,
            color="#d97706",
            alpha=0.85,
            label="Between-Person (Personal Mean)",
        )
        ax.axvline(0.0, color="#334155", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel(f"Pearson Correlation with {target_col.title()}")
        ax.set_title(f"Within-Person vs. Between-Person Associations with Daily {target_col.title()}")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    p2 = out_dir / "within_vs_between_correlations.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved["within_vs_between_correlations"] = p2

    # 3) Sample Individual Personal-Baseline Deviations (4 participants)
    panel_pids = (
        decomp[decomp[target_col].notna()]["participant_id"].value_counts().head(4).index.tolist()
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), dpi=300, sharex=False)
    axes_flat = axes.ravel()
    for idx, ax in enumerate(axes_flat):
        if idx >= len(panel_pids):
            ax.axis("off")
            continue
        pid = panel_pids[idx]
        sub = decomp[
            (decomp["participant_id"] == pid)
            & (decomp["study_day"] <= max_days)
            & decomp[f"{target_col}__within"].notna()
        ].sort_values("study_day")
        p_mean = float(sub[f"{target_col}__between"].iloc[0]) if not sub.empty else float("nan")
        ax.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
        ax.plot(
            sub["study_day"],
            sub[f"{target_col}__within"],
            marker="o",
            markersize=3.0,
            linewidth=1.4,
            color="#2563eb",
        )
        short_id = pid[:8] + "..." if len(pid) > 10 else pid
        ax.set_title(f"Participant {short_id} (Personal Mean = {p_mean:.2f})", fontsize=9.5)
        ax.set_xlabel("Study Day", fontsize=8.5)
        ax.set_ylabel("Within-Person Stress Dev", fontsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle("Individual Within-Person Stress Deviations Around Personal Baseline", fontsize=11.5)
    fig.tight_layout()
    p3 = out_dir / "individual_baseline_deviations.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved["individual_baseline_deviations"] = p3

    return saved


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Run PhenoStress Phase 7 kinematics, personal baselines, and within/between plots."
    )
    parser.add_argument("--input-csv", required=True, help="Path to PhenoStress daily CSV")
    parser.add_argument("--output-dir", required=True, help="Directory for CSV tables and PNG plots")
    parser.add_argument("--target-col", default="stress")
    parser.add_argument("--max-days", type=int, default=70)
    args = parser.parse_args()

    df = pd.read_csv(
        args.input_csv,
        dtype={"participant_id": "string", "date": "string"},
        encoding="utf-8-sig",
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = compute_kinematics_summary(df, target_col=args.target_col)
    summary_path = out_dir / "kinematics_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    beh_cols = [c for c in summary["variable"].tolist() if c != args.target_col]
    decomp = compute_explanatory_decomposition(df, [args.target_col, *beh_cols])
    decomp_path = out_dir / "explanatory_within_between.csv"
    decomp.drop(columns=["_dt"], errors="ignore").to_csv(decomp_path, index=False, encoding="utf-8-sig")

    plots = plot_kinematics_figures(
        df,
        output_dir=out_dir,
        target_col=args.target_col,
        max_days=args.max_days,
    )

    print(f"Saved kinematics summary ({len(summary)} variables) -> {summary_path}")
    print(summary[["variable", "n_participants", "icc", "mean_rmssd", "r_between_with_target", "r_within_with_target"]].to_string(index=False))
    for name, path in plots.items():
        print(f"Saved plot [{name}] -> {path}")


if __name__ == "__main__":
    _cli()