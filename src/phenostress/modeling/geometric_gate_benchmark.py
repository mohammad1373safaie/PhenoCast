from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from phenostress.analysis.statistical_inference import run_statistical_inference_suite
from phenostress.contracts.models import ColumnMapping, HybridConfig, StudyConfig
from phenostress.data.importer import import_dataset
from phenostress.features.builder import build_features
from phenostress.modeling.baselines import fit_population_ridge
from phenostress.modeling.hybrid import (
    apply_adaptive_gate,
    build_gate_input_matrix,
    compute_expanding_oos_train_predictions,
    compute_personal_residual_history,
    fit_adaptive_sigmoid_gate,
    fit_fixed_personal_weight,
)

try:
    from catboost import CatBoostRegressor  # type: ignore

    _HAS_CATBOOST = True
except Exception:
    _HAS_CATBOOST = False


@dataclass(frozen=True)
class WeightedGeometricGateConfig:
    """
    Upgraded Weighted Geometric Hybrid Gate (v2 — One-Sided Reliability Throttle):
        alpha_{i,t} = alpha_max * (H_{i,t}^w_H) * (R_eff_{i,t}^w_R) * (Q_{i,t}^w_Q)
    """

    w_h: float = 0.45
    w_r: float = 0.35
    w_q: float = 0.20
    tau_days: float = 10.0
    ewma_lambda: float = 0.85
    quality_window_days: int = 7
    alpha_max: float = 0.85
    min_personal_errors: int = 5
    eps: float = 1e-4


def add_causal_within_person_deviations(
    daily_df: pd.DataFrame,
    min_periods: int = 3,
) -> pd.DataFrame:
    """
    Compute strictly causal expanding within-person deviations for all passive sensing
    and feature++ columns BEFORE handing off to PhenoStress build_features:
        feature_<name>__cdev = X_{i,t} - expanding_mean(X_{i, 1:t})
    Prevents Simpson's paradox sign cancellation in linear population models without
    introducing any longitudinal data leakage.
    """
    out = daily_df.copy()
    out["participant_id"] = out["participant_id"].astype("string").str.strip()
    out["_dt"] = pd.to_datetime(out["date"], format="%Y-%m-%d", errors="coerce")
    out = out.sort_values(["participant_id", "_dt"], ignore_index=True)

    candidate_cols = [
        c
        for c in out.columns
        if c.startswith("feature_")
        and not c.startswith("feature_ema_")
        and not c.endswith("__cdev")
        and c != "feature_exam"
    ]

    for col in candidate_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        exp_mean = (
            out.groupby("participant_id", sort=False)[col]
            .apply(lambda s: s.expanding(min_periods=min_periods).mean())
            .reset_index(level=0, drop=True)
        )
        out[f"{col}__cdev"] = out[col] - exp_mean

    return out.drop(columns=["_dt"])


def slice_protocol_window(
    daily_df: pd.DataFrame,
    window_days: int | None = None,
) -> pd.DataFrame:
    """
    Optionally slice each participant's timeline to the first `window_days` calendar days
    starting from their first valid stress observation (e.g., 49 days matching the
    Shiraz University exam-period protocol).
    """
    if window_days is None:
        return daily_df.copy()

    out = daily_df.copy()
    out["participant_id"] = out["participant_id"].astype("string").str.strip()
    out["_dt"] = pd.to_datetime(out["date"], format="%Y-%m-%d", errors="coerce")
    out["stress"] = pd.to_numeric(out["stress"], errors="coerce")

    first_valid = (
        out.loc[out["stress"].notna()]
        .groupby("participant_id")["_dt"]
        .min()
    )
    out["_start_dt"] = out["participant_id"].map(first_valid)
    rel_days = (out["_dt"] - out["_start_dt"]).dt.days
    keep = rel_days.notna() & (rel_days >= 0) & (rel_days < int(window_days))
    return out.loc[keep].drop(columns=["_dt", "_start_dt"]).reset_index(drop=True)


def compute_history_sufficiency(history_days: np.ndarray, tau_days: float) -> np.ndarray:
    """Empirical Bayes shrinkage curve H_{i,t} = n_{i,t} / (n_{i,t} + tau)."""
    n = np.maximum(0.0, np.nan_to_num(history_days.astype(float), nan=0.0))
    return n / (n + max(1e-6, float(tau_days)))


def compute_causal_quality_index(
    df: pd.DataFrame,
    window_days: int = 7,
) -> np.ndarray:
    """
    Strictly causal rolling quality index Q_{i,t} in [0, 1] over the recent W-day window:
        Q_{i,t} = 0.50 * C_EMA_{i,t} + 0.50 * C_Sensor_{i,t}
    """
    n_rows = len(df)
    q_index = np.zeros(n_rows, dtype=float)
    origin_ns = pd.to_datetime(df["origin_date"], format="%Y-%m-%d").to_numpy(dtype="datetime64[D]")
    has_ema = df["feature_stress_today"].notna().to_numpy(dtype=float)
    cov_sensor = pd.to_numeric(df["feature_coverage"], errors="coerce").to_numpy(dtype=float)

    for _, idx_arr in df.groupby("participant_id", sort=False).indices.items():
        order = np.argsort(origin_ns[idx_arr], kind="mergesort")
        p_idx = idx_arr[order]
        p_origin = origin_ns[p_idx]
        p_ema = has_ema[p_idx]
        p_sens = cov_sensor[p_idx]

        for local_i, global_i in enumerate(p_idx):
            cur_d = p_origin[local_i]
            age = (cur_d - p_origin[: local_i + 1]).astype("timedelta64[D]").astype(int)
            in_win = (age >= 0) & (age < window_days)

            c_ema = float(np.mean(p_ema[: local_i + 1][in_win])) if np.any(in_win) else 0.0
            sens_win = p_sens[: local_i + 1][in_win]
            valid_sens = sens_win[np.isfinite(sens_win)]
            c_sens = float(np.clip(np.mean(valid_sens), 0.0, 1.0)) if len(valid_sens) > 0 else 0.0
            q_index[global_i] = 0.50 * c_ema + 0.50 * c_sens

    return np.clip(q_index, 0.0, 1.0)


def compute_causal_relative_reliability(
    df: pd.DataFrame,
    oos_pop_preds: np.ndarray,
    personal_delta: np.ndarray,
    ewma_lambda: float = 0.85,
    min_personal_errors: int = 5,
    eps: float = 1e-4,
) -> np.ndarray:
    """
    One-sided causal reliability throttle R_eff_{i,t} in (0, 1]:
        R_eff_{i,t} = min(1.0, (E_pop_{i,t} + eps) / (E_ind_{i,t} + eps))

    Avoids double shrinkage when personalization is helping or equal (R_eff = 1.0),
    while smoothly throttling down alpha whenever individual error exceeds population error.
    Uses conservative prior 0.50 when eligible past outcomes < min_personal_errors.
    """
    n_rows = len(df)
    r_index = np.full(n_rows, 0.5, dtype=float)

    origin_ns = pd.to_datetime(df["origin_date"], format="%Y-%m-%d").to_numpy(dtype="datetime64[D]")
    target_ns = pd.to_datetime(df["target_date"], format="%Y-%m-%d").to_numpy(dtype="datetime64[D]")
    observed_y = pd.to_numeric(df["observed_target"], errors="coerce").to_numpy(dtype=float)

    abs_err_pop = np.abs(observed_y - oos_pop_preds)
    abs_err_ind = np.abs(observed_y - (oos_pop_preds + personal_delta))
    valid_mask = np.isfinite(abs_err_pop) & np.isfinite(abs_err_ind)

    for _, idx_arr in df.groupby("participant_id", sort=False).indices.items():
        order = np.argsort(origin_ns[idx_arr], kind="mergesort")
        p_idx = idx_arr[order]
        p_origin = origin_ns[p_idx]
        p_target = target_ns[p_idx]
        p_epop = abs_err_pop[p_idx]
        p_eind = abs_err_ind[p_idx]
        p_valid = valid_mask[p_idx]

        for local_i, global_i in enumerate(p_idx):
            if local_i == 0:
                continue
            cur_d = p_origin[local_i]
            eligible = p_valid[:local_i] & (p_target[:local_i] <= cur_d)
            n_elig = int(np.sum(eligible))
            if n_elig < min_personal_errors:
                r_index[global_i] = 0.5
                continue

            ep = p_epop[:local_i][eligible]
            ei = p_eind[:local_i][eligible]
            exponents = np.arange(n_elig - 1, -1, -1, dtype=float)
            weights = ewma_lambda**exponents
            weights /= np.sum(weights)

            ewma_pop = float(np.sum(weights * ep))
            ewma_ind = float(np.sum(weights * ei))
            r_index[global_i] = min(1.0, (ewma_pop + eps) / (ewma_ind + eps))

    return np.clip(r_index, 0.0, 1.0)


def compute_weighted_geometric_gate(
    h_vals: np.ndarray,
    r_vals: np.ndarray,
    q_vals: np.ndarray,
    cfg: WeightedGeometricGateConfig,
) -> np.ndarray:
    """
    Evaluate Weighted Geometric Gate:
        alpha_{i,t} = alpha_max * (H^w_H) * (R_eff^w_R) * (Q^w_Q)
    """
    w_sum = cfg.w_h + cfg.w_r + cfg.w_q
    if w_sum <= 0.0:
        return np.zeros_like(h_vals, dtype=float)
    wh = cfg.w_h / w_sum
    wr = cfg.w_r / w_sum
    wq = cfg.w_q / w_sum

    h_c = np.clip(np.nan_to_num(h_vals, nan=0.0), 0.0, 1.0)
    r_c = np.clip(np.nan_to_num(r_vals, nan=0.5), 0.0, 1.0)
    q_c = np.clip(np.nan_to_num(q_vals, nan=0.0), 0.0, 1.0)

    term_h = np.where(wh > 0.0, np.power(h_c, wh), 1.0)
    term_r = np.where(wr > 0.0, np.power(r_c, wr), 1.0)
    term_q = np.where(wq > 0.0, np.power(q_c, wq), 1.0)

    alpha = float(cfg.alpha_max) * term_h * term_r * term_q
    return np.clip(alpha, 0.0, float(cfg.alpha_max))


def _fit_nonlinear_model(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    seed: int = 7,
) -> tuple[object, str]:
    """Fit CatBoostRegressor if installed, otherwise HistGradientBoostingRegressor."""
    X_train = train_df[feature_columns].to_numpy(dtype=float)
    y_train = train_df["observed_target"].to_numpy(dtype=float)

    if _HAS_CATBOOST:
        model = CatBoostRegressor(
            iterations=180,
            depth=4,
            learning_rate=0.05,
            loss_function="MAE",
            random_seed=seed,
            verbose=False,
        )
        model.fit(X_train, y_train)
        return model, "CatBoost"

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "gbdt",
                HistGradientBoostingRegressor(
                    max_iter=150,
                    max_depth=4,
                    learning_rate=0.05,
                    loss="absolute_error",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe, "HistGBDT"


def _assign_chronological_splits(
    table: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> pd.DataFrame:
    out = table.copy()
    out["split"] = "unused"
    origin_dt = pd.to_datetime(out["origin_date"], format="%Y-%m-%d")
    target_dt = pd.to_datetime(out["target_date"], format="%Y-%m-%d")

    for pid, idx_arr in out.groupby("participant_id", sort=False).indices.items():
        sub_mask = out.index.isin(idx_arr) & out["observed_target"].notna()
        valid_dates = sorted(origin_dt.loc[sub_mask].unique())
        n_d = len(valid_dates)
        if n_d < 10:
            continue
        i_val = max(3, int(n_d * train_frac))
        i_test = max(i_val + 2, int(n_d * (train_frac + val_frac)))
        if i_test >= n_d - 1:
            continue

        val_start = valid_dates[i_val]
        test_start = valid_dates[i_test]

        is_p = out["participant_id"] == pid
        out.loc[is_p & (origin_dt < val_start) & (target_dt < val_start), "split"] = "train"
        out.loc[
            is_p & (origin_dt >= val_start) & (origin_dt < test_start) & (target_dt < test_start),
            "split",
        ] = "val"
        out.loc[is_p & (origin_dt >= test_start), "split"] = "test"

    return out


def _evaluate_predictions(df_eval: pd.DataFrame, preds: np.ndarray) -> dict[str, float]:
    y_true = df_eval["observed_target"].to_numpy(dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(preds)
    if not np.any(valid):
        return {
            "n_test_rows": 0,
            "n_test_participants": 0,
            "participant_macro_mae": float("nan"),
            "overall_mae": float("nan"),
            "overall_rmse": float("nan"),
            "r2": float("nan"),
        }

    yt = y_true[valid]
    yp = preds[valid]
    pids = df_eval.loc[valid, "participant_id"]
    abs_err = np.abs(yt - yp)

    per_p_mae = pd.Series(abs_err).groupby(pids.to_numpy()).mean()
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {
        "n_test_rows": int(len(yt)),
        "n_test_participants": int(per_p_mae.shape[0]),
        "participant_macro_mae": float(per_p_mae.mean()),
        "overall_mae": float(np.mean(abs_err)),
        "overall_rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
        "r2": float(r2),
    }


def _tune_geometric_gate_on_val(
    val_df: pd.DataFrame,
    pop_pred_val: np.ndarray,
    personal_delta_val: np.ndarray,
    hist_days_val: np.ndarray,
    r_val: np.ndarray,
    q_val: np.ndarray,
    base_cfg: WeightedGeometricGateConfig,
) -> WeightedGeometricGateConfig:
    weight_grid = [
        (0.45, 0.35, 0.20),
        (0.50, 0.30, 0.20),
        (0.50, 0.35, 0.15),
        (0.40, 0.40, 0.20),
        (0.40, 0.35, 0.25),
    ]
    tau_grid = (5.0, 7.0, 10.0, 14.0)
    alpha_max_grid = (0.80, 0.85, 0.90, 0.95, 1.00)

    best_cfg = base_cfg
    best_mae = float("inf")
    for wh, wr, wq in weight_grid:
        for tau in tau_grid:
            h_val = compute_history_sufficiency(hist_days_val, tau_days=tau)
            for amax in alpha_max_grid:
                cand = WeightedGeometricGateConfig(
                    w_h=wh,
                    w_r=wr,
                    w_q=wq,
                    tau_days=tau,
                    ewma_lambda=base_cfg.ewma_lambda,
                    quality_window_days=base_cfg.quality_window_days,
                    alpha_max=amax,
                    min_personal_errors=base_cfg.min_personal_errors,
                    eps=base_cfg.eps,
                )
                alpha = compute_weighted_geometric_gate(h_val, r_val, q_val, cand)
                pred = pop_pred_val + alpha * personal_delta_val
                score = _evaluate_predictions(val_df, pred)["participant_macro_mae"]
                if np.isfinite(score) and score < best_mae - 1e-12:
                    best_mae = score
                    best_cfg = cand
    return best_cfg


def run_phase8_benchmark(
    daily_df: pd.DataFrame,
    output_dir: str | Path,
    ridge_alpha: float = 10.0,
    window_days: int | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Execute Phase 8 v2 end-to-end:
      - Optional protocol window slicing (e.g., 49 days matching Shiraz protocol)
      - Causal within-person deviations (__cdev) to prevent Simpson's paradox in linear models
      - 4-Stage Incremental Validity Ladder evaluated with BOTH Ridge and CatBoost/HistGBDT
      - One-sided reliability throttle R_eff + Hybrid Gate comparison & Ablation Study
      - Early vs. Mid vs. Late history breakdown on test set
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sliced = slice_protocol_window(daily_df, window_days=window_days)
    enriched = add_causal_within_person_deviations(sliced, min_periods=3)

    scfg = StudyConfig(study_id="phase8_v2_benchmark", data_mode="real")
    imp = import_dataset(
        source=enriched,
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
        raise RuntimeError(f"خطا در ورود داده: {imp.errors}")

    fset = build_features(imp.dataset)
    if fset.table is None:
        raise RuntimeError(f"خطا در ساخت ویژگی‌ها: {fset.errors}")

    df = _assign_chronological_splits(fset.table)
    train_df = df[(df["split"] == "train") & df["observed_target"].notna()]
    val_df = df[(df["split"] == "val") & df["observed_target"].notna()]
    test_df = df[(df["split"] == "test") & df["observed_target"].notna()]

    all_feats = list(fset.feature_columns)
    base_feats = [
        c
        for c in (
            "feature_stress_today",
            "feature_stress_lag1",
            "feature_stress_mean7",
            "feature_history_days",
            "feature_weekday_sin",
            "feature_weekday_cos",
            "feature_exam",
        )
        if c in all_feats
    ]
    ema_feats = [c for c in all_feats if c.startswith("feature_ema_")]
    cdev_feats = [c for c in all_feats if c.endswith("__cdev")]
    raw_passive_feats = [
        c
        for c in all_feats
        if c not in base_feats
        and c not in ema_feats
        and c not in cdev_feats
        and c != "feature_coverage"
    ]

    stage_defs: list[tuple[str, list[str]]] = [
        ("Stage1_Baseline_History_Calendar", base_feats),
        ("Stage2_Baseline_Plus_EMA", sorted(set(base_feats + ema_feats))),
        ("Stage3a_Baseline_Plus_Passive_Raw", sorted(set(base_feats + raw_passive_feats))),
        ("Stage3b_Baseline_Plus_Passive_CausalDev", sorted(set(base_feats + cdev_feats))),
        (
            "Stage4_Full_Multimodal_CausalDev",
            sorted(set(base_feats + ema_feats + cdev_feats)),
        ),
    ]

    # --- Part A: 4-Stage Incremental Validity (Ridge vs. CatBoost/HistGBDT) ---
    stage_rows: list[dict[str, float | int | str]] = []
    for stage_name, cols in stage_defs:
        if not cols:
            continue
        pop_ridge = fit_population_ridge(train_df, cols, ridge_alpha=ridge_alpha)
        ridge_preds = pop_ridge.predict(test_df[cols].to_numpy(dtype=float))
        m_ridge = _evaluate_predictions(test_df, ridge_preds)
        stage_rows.append(
            {"stage": stage_name, "backbone": "Ridge", "n_features": len(cols), **m_ridge}
        )

        nl_model, nl_name = _fit_nonlinear_model(train_df, cols)
        nl_preds = nl_model.predict(test_df[cols].to_numpy(dtype=float))
        m_nl = _evaluate_predictions(test_df, nl_preds)
        stage_rows.append(
            {"stage": stage_name, "backbone": nl_name, "n_features": len(cols), **m_nl}
        )

    stage_df = pd.DataFrame(stage_rows)
    stage_df.to_csv(out_dir / "stage_incremental_validity.csv", index=False, encoding="utf-8-sig")

    # --- Part B: Hybrid Gate Comparison & Ablation on Stage 4 (CausalDev Multimodal) ---
    full_feats = stage_defs[-1][1]
    hcfg = HybridConfig(ridge_alpha=ridge_alpha, min_personal_errors=5)
    prior_cfg = WeightedGeometricGateConfig()

    pop_full = fit_population_ridge(train_df, full_feats, ridge_alpha=ridge_alpha)
    oos_pop = compute_expanding_oos_train_predictions(df, full_feats, ridge_alpha=ridge_alpha)
    non_train_mask = df["split"].isin(["val", "test"])
    oos_pop[non_train_mask.to_numpy()] = pop_full.predict(
        df.loc[non_train_mask, full_feats].to_numpy(dtype=float)
    )

    personal_delta, past_err_count = compute_personal_residual_history(df, oos_pop, hcfg)
    q_all = compute_causal_quality_index(df, window_days=prior_cfg.quality_window_days)
    r_all = compute_causal_relative_reliability(
        df,
        oos_pop,
        personal_delta,
        ewma_lambda=prior_cfg.ewma_lambda,
        min_personal_errors=prior_cfg.min_personal_errors,
        eps=prior_cfg.eps,
    )
    hist_all = df["feature_history_days"].to_numpy(dtype=float)
    h_prior_all = compute_history_sufficiency(hist_all, tau_days=prior_cfg.tau_days)

    val_idx = val_df.index.to_numpy()
    test_idx = test_df.index.to_numpy()

    pop_val, pop_test = oos_pop[val_idx], oos_pop[test_idx]
    delta_val, delta_test = personal_delta[val_idx], personal_delta[test_idx]
    perr_val, perr_test = past_err_count[val_idx], past_err_count[test_idx]

    best_fixed_w, _ = fit_fixed_personal_weight(
        val_df, pop_val, delta_val, perr_val, hcfg.min_personal_errors
    )
    gate_X_all = build_gate_input_matrix(
        hist_all,
        df["feature_coverage"].to_numpy(dtype=float),
        past_err_count,
    )
    sig_fit = fit_adaptive_sigmoid_gate(
        val_df, gate_X_all[val_idx], pop_val, delta_val, perr_val, hcfg
    )
    alpha_sigmoid_test = apply_adaptive_gate(
        gate_X_all[test_idx],
        sig_fit.beta,
        perr_test,
        hcfg.min_personal_errors,
        fallback_zero=sig_fit.fallback_used,
    )

    tuned_cfg = _tune_geometric_gate_on_val(
        val_df=val_df,
        pop_pred_val=pop_val,
        personal_delta_val=delta_val,
        hist_days_val=hist_all[val_idx],
        r_val=r_all[val_idx],
        q_val=q_all[val_idx],
        base_cfg=prior_cfg,
    )

    h_tuned_test = compute_history_sufficiency(hist_all[test_idx], tau_days=tuned_cfg.tau_days)
    alpha_geo_prior = compute_weighted_geometric_gate(
        h_prior_all[test_idx], r_all[test_idx], q_all[test_idx], prior_cfg
    )
    alpha_geo_tuned = compute_weighted_geometric_gate(
        h_tuned_test, r_all[test_idx], q_all[test_idx], tuned_cfg
    )

    alpha_no_h = compute_weighted_geometric_gate(
        h_prior_all[test_idx],
        r_all[test_idx],
        q_all[test_idx],
        WeightedGeometricGateConfig(w_h=0.0, w_r=prior_cfg.w_r, w_q=prior_cfg.w_q, alpha_max=prior_cfg.alpha_max),
    )
    alpha_no_r = compute_weighted_geometric_gate(
        h_prior_all[test_idx],
        r_all[test_idx],
        q_all[test_idx],
        WeightedGeometricGateConfig(w_h=prior_cfg.w_h, w_r=0.0, w_q=prior_cfg.w_q, alpha_max=prior_cfg.alpha_max),
    )
    alpha_no_q = compute_weighted_geometric_gate(
        h_prior_all[test_idx],
        r_all[test_idx],
        q_all[test_idx],
        WeightedGeometricGateConfig(w_h=prior_cfg.w_h, w_r=prior_cfg.w_r, w_q=0.0, alpha_max=prior_cfg.alpha_max),
    )

    active_test = (perr_test >= hcfg.min_personal_errors).astype(float)
    model_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "Population_Ridge (alpha=0)": (pop_test, np.zeros_like(pop_test)),
        f"Fixed_Weight_Val (w={best_fixed_w:.2f})": (
            pop_test + (best_fixed_w * active_test) * delta_test,
            best_fixed_w * active_test,
        ),
        "Constant_Weight (alpha=0.50)": (
            pop_test + (0.50 * active_test) * delta_test,
            0.50 * active_test,
        ),
        "Full_Personal (alpha=1.00)": (
            pop_test + active_test * delta_test,
            active_test,
        ),
        "Adaptive_Sigmoid_Gate (Phase3)": (
            pop_test + alpha_sigmoid_test * delta_test,
            alpha_sigmoid_test,
        ),
        "Hybrid_Geometric_Prior_v2": (
            pop_test + alpha_geo_prior * delta_test,
            alpha_geo_prior,
        ),
        "Hybrid_Geometric_Tuned_v2": (
            pop_test + alpha_geo_tuned * delta_test,
            alpha_geo_tuned,
        ),
        "Ablation_No_H (w_H=0)": (pop_test + alpha_no_h * delta_test, alpha_no_h),
        "Ablation_No_R (w_R=0)": (pop_test + alpha_no_r * delta_test, alpha_no_r),
        "Ablation_No_Q (w_Q=0)": (pop_test + alpha_no_q * delta_test, alpha_no_q),
    }

    ablation_rows: list[dict[str, float | int | str]] = []
    for name, (preds, alphas) in model_preds.items():
        m = _evaluate_predictions(test_df, preds)
        ablation_rows.append(
            {
                "model": name,
                "mean_alpha": float(np.mean(alphas)) if len(alphas) > 0 else float("nan"),
                "std_alpha": float(np.std(alphas)) if len(alphas) > 0 else float("nan"),
                **m,
            }
        )

    ablation_df = pd.DataFrame(ablation_rows).sort_values("participant_macro_mae", ignore_index=True)
    ablation_df.to_csv(out_dir / "hybrid_gate_ablation.csv", index=False, encoding="utf-8-sig")

    # Phase 12: Export row-level test predictions & run Cluster Bootstrap 95% CI + Wilcoxon (Holm-Bonferroni)
    meta_cols = [c for c in ("participant_id", "origin_date", "target_date", "date", "observed_target") if c in test_df.columns]
    pred_table = test_df[meta_cols].copy()
    for name, (preds, _) in model_preds.items():
        pred_table[name] = np.asarray(preds, dtype=float)
    pred_table.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    stats_res = run_statistical_inference_suite(
        pred_table,
        list(model_preds.keys()),
        output_dir=out_dir,
        n_boot=2000,
        seed=42,
    )

    # --- Part C: Early vs. Mid vs. Late History Breakdown on Test Set ---
    hist_test = hist_all[test_idx]
    stage_masks = {
        "Early_History (<=14d)": hist_test <= 14,
        "Mid_History (15-30d)": (hist_test > 14) & (hist_test <= 30),
        "Late_History (>30d)": hist_test > 30,
    }
    key_models = [
        "Population_Ridge (alpha=0)",
        "Full_Personal (alpha=1.00)",
        "Adaptive_Sigmoid_Gate (Phase3)",
        "Hybrid_Geometric_Prior_v2",
        "Hybrid_Geometric_Tuned_v2",
    ]
    hist_rows: list[dict[str, float | int | str]] = []
    for bucket_name, b_mask in stage_masks.items():
        if not np.any(b_mask):
            continue
        sub_df = test_df.iloc[b_mask]
        for m_name in key_models:
            preds_full, alphas_full = model_preds[m_name]
            bm = _evaluate_predictions(sub_df, preds_full[b_mask])
            hist_rows.append(
                {
                    "history_bucket": bucket_name,
                    "model": m_name,
                    "mean_alpha": float(np.mean(alphas_full[b_mask])),
                    **bm,
                }
            )
    hist_breakdown_df = pd.DataFrame(hist_rows)
    hist_breakdown_df.to_csv(out_dir / "history_stage_breakdown.csv", index=False, encoding="utf-8-sig")

    tuned_summary = pd.DataFrame(
        [
            {
                "config": "Prior_Default_v2",
                "w_h": prior_cfg.w_h,
                "w_r": prior_cfg.w_r,
                "w_q": prior_cfg.w_q,
                "tau_days": prior_cfg.tau_days,
                "alpha_max": prior_cfg.alpha_max,
            },
            {
                "config": "Validation_Tuned_v2",
                "w_h": tuned_cfg.w_h,
                "w_r": tuned_cfg.w_r,
                "w_q": tuned_cfg.w_q,
                "tau_days": tuned_cfg.tau_days,
                "alpha_max": tuned_cfg.alpha_max,
            },
        ]
    )
    tuned_summary.to_csv(out_dir / "gate_hyperparameters.csv", index=False, encoding="utf-8-sig")

    # Plot comparison bar chart (300 DPI)
    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=300)
    plot_df = ablation_df.sort_values("participant_macro_mae", ascending=False)
    colors = [
        "#0f766e" if "Geometric" in m else ("#2563eb" if "Sigmoid" in m else "#64748b")
        for m in plot_df["model"]
    ]
    ax.barh(plot_df["model"], plot_df["participant_macro_mae"], color=colors, alpha=0.9)
    ax.set_xlabel("Test Participant-Macro MAE (Lower is Better)")
    title_suffix = f" ({window_days}-Day Protocol Window)" if window_days else " (Full Timeline)"
    ax.set_title(f"Phase 8 v2: Hybrid Gate Comparison & Ablation{title_suffix}")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "phase8_model_comparison.png", dpi=300)
    plt.close(fig)

    return {
        "stage_incremental_validity": stage_df,
        "hybrid_gate_ablation": ablation_df,
        "history_stage_breakdown": hist_breakdown_df,
        "gate_hyperparameters": tuned_summary,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 8 v2 benchmark: causal within-person deviations, CatBoost, R_eff gate, and 49-day window."
    )
    parser.add_argument("--input-csv", required=True, help="Path to PhenoStress daily CSV")
    parser.add_argument("--output-dir", required=True, help="Directory for Phase 8 v2 outputs")
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument(
        "--window-days",
        type=int,
        default=None,
        help="Optional per-participant calendar window (e.g., 49 for Shiraz exam-period protocol)",
    )
    args = parser.parse_args()

    df = pd.read_csv(
        args.input_csv,
        dtype={"participant_id": "string", "date": "string"},
        encoding="utf-8-sig",
    )
    results = run_phase8_benchmark(
        df,
        output_dir=args.output_dir,
        ridge_alpha=args.ridge_alpha,
        window_days=args.window_days,
    )

    print("\n=== 4-Stage Incremental Validity (Ridge vs. Nonlinear) ===")
    print(
        results["stage_incremental_validity"][
            ["stage", "backbone", "n_features", "participant_macro_mae", "overall_mae", "overall_rmse"]
        ].to_string(index=False)
    )
    print("\n=== Hybrid Gate Comparison & Ablation (Test Set) ===")
    print(
        results["hybrid_gate_ablation"][
            ["model", "mean_alpha", "participant_macro_mae", "overall_mae", "overall_rmse"]
        ].to_string(index=False)
    )
    if not results["history_stage_breakdown"].empty:
        print("\n=== History-Stage Breakdown (Early vs. Mid vs. Late) ===")
        print(
            results["history_stage_breakdown"][
                ["history_bucket", "model", "n_test_rows", "mean_alpha", "participant_macro_mae"]
            ].to_string(index=False)
        )
    print("\n=== Gate Hyperparameters ===")
    print(results["gate_hyperparameters"].to_string(index=False))


if __name__ == "__main__":
    _cli()