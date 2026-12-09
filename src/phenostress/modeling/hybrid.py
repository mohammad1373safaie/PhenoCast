from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from phenostress.contracts.models import HybridConfig
from phenostress.modeling.baselines import fit_population_ridge


@dataclass(frozen=True)
class GateFitResult:
    beta: np.ndarray
    success: bool
    message: str
    val_loss: float
    fallback_used: bool


def compute_expanding_oos_train_predictions(
    df: pd.DataFrame,
    feature_columns: list[str],
    ridge_alpha: float,
    min_prior_samples: int = 8,
) -> np.ndarray:
    """
    Section 10.2: Generate strictly out-of-sample population predictions within the
    training period using expanding chronological windows with boundary purging.
    In-sample errors of the final model are NEVER used.
    """
    oos_preds = np.full(len(df), np.nan, dtype=float)
    train_mask = df["split"] == "train"
    if not train_mask.any():
        return oos_preds

    origin_dt = pd.to_datetime(df["origin_date"], format="%Y-%m-%d")
    target_dt = pd.to_datetime(df["target_date"], format="%Y-%m-%d")
    train_dates = sorted(origin_dt.loc[train_mask].unique())
    n_dates = len(train_dates)
    if n_dates < 4:
        return oos_preds

    warmup_idx = max(3, n_dates // 4)
    remaining = n_dates - warmup_idx
    n_blocks = min(8, max(1, remaining))
    block_step = max(1, remaining // n_blocks)

    idx = warmup_idx
    while idx < n_dates:
        block_start = train_dates[idx]
        next_idx = min(n_dates, idx + block_step)
        block_end = train_dates[next_idx] if next_idx < n_dates else None

        # Strictly prior rows with explicit purging: target_date < block_start
        prior_mask = (
            train_mask
            & (origin_dt < block_start)
            & (target_dt < block_start)
            & df["observed_target"].notna()
        )
        if block_end is not None:
            pred_mask = train_mask & (origin_dt >= block_start) & (origin_dt < block_end)
        else:
            pred_mask = train_mask & (origin_dt >= block_start)

        if int(prior_mask.sum()) >= min_prior_samples and pred_mask.any():
            prior_df = df.loc[prior_mask]
            block_model = fit_population_ridge(prior_df, feature_columns, ridge_alpha)
            X_block = df.loc[pred_mask, feature_columns].to_numpy(dtype=float)
            oos_preds[pred_mask.to_numpy()] = block_model.predict(X_block)

        idx = next_idx

    return oos_preds


def compute_personal_residual_history(
    df: pd.DataFrame,
    oos_population_preds: np.ndarray,
    hybrid_config: HybridConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Section 10.2: For each row (participant p, origin_date t), compute:
      - personal_delta = sum(recent_errors) / (n + shrinkage) if n >= min_personal_errors else 0.0
      - past_errors_count = n

    Strict temporal causality:
      A past error e_j = observed_target_j - oos_pop_pred_j is eligible at origin_date t ONLY IF:
        1) Same participant p
        2) oos_pop_pred_j and observed_target_j are finite
        3) target_date_j <= origin_date_t (outcome actually occurred on or before day t)
        4) 0 <= (origin_date_t - target_date_j).days < history_window_days
        5) If target_received_at is present, target_received_at_j <= cutoff_at_t
    """
    n_rows = len(df)
    personal_delta = np.zeros(n_rows, dtype=float)
    past_errors_count = np.zeros(n_rows, dtype=int)

    window_days = int(hybrid_config.history_window_days)
    min_errors = int(hybrid_config.min_personal_errors)
    shrinkage = float(hybrid_config.shrinkage)

    origin_ns = pd.to_datetime(df["origin_date"], format="%Y-%m-%d").to_numpy(dtype="datetime64[D]")
    target_ns = pd.to_datetime(df["target_date"], format="%Y-%m-%d").to_numpy(dtype="datetime64[D]")
    cutoff_ts = pd.to_datetime(df["cutoff_at"]).to_numpy(dtype="datetime64[s]")
    has_target_rec = "target_received_at" in df.columns and df["target_received_at"].notna().any()
    if has_target_rec:
        target_rec_ts = pd.to_datetime(df["target_received_at"]).to_numpy(dtype="datetime64[s]")
    else:
        target_rec_ts = None

    observed_y = df["observed_target"].to_numpy(dtype=float)
    raw_errors = observed_y - oos_population_preds
    valid_error_mask = np.isfinite(raw_errors)

    # Group by participant to compute strictly causal trailing residual bias
    for _, idx_arr in df.groupby("participant_id", sort=False).indices.items():
        # Sort participant row indices chronologically by origin_date
        order = np.argsort(origin_ns[idx_arr], kind="mergesort")
        p_indices = idx_arr[order]

        p_origin = origin_ns[p_indices]
        p_target = target_ns[p_indices]
        p_cutoff = cutoff_ts[p_indices]
        p_errors = raw_errors[p_indices]
        p_valid = valid_error_mask[p_indices]
        p_trec = target_rec_ts[p_indices] if target_rec_ts is not None else None

        for local_i, global_i in enumerate(p_indices):
            if local_i == 0:
                continue
            cur_origin = p_origin[local_i]
            cur_cutoff = p_cutoff[local_i]

            # Examine strictly prior predictions j < local_i
            prev_targets = p_target[:local_i]
            age_days = (cur_origin - prev_targets).astype("timedelta64[D]").astype(int)

            eligible = p_valid[:local_i] & (age_days >= 0) & (age_days < window_days)
            if p_trec is not None:
                prev_trec = p_trec[:local_i]
                trec_ok = np.isnat(prev_trec) | (prev_trec <= cur_cutoff)
                eligible = eligible & trec_ok

            recent = p_errors[:local_i][eligible]
            n_err = int(len(recent))
            past_errors_count[global_i] = n_err
            if n_err >= min_errors:
                personal_delta[global_i] = float(np.sum(recent)) / (n_err + shrinkage)
            else:
                personal_delta[global_i] = 0.0

    return personal_delta, past_errors_count


def build_gate_input_matrix(
    history_days: np.ndarray,
    quality_coverage: np.ndarray,
    past_errors_count: np.ndarray,
) -> np.ndarray:
    """
    Section 10.3 exact 5-dimensional gate input:
      [1, log1p(history_days)/4, 0 if missing else coverage, int(missing), log1p(past_errors_count)/4]
    """
    hist = np.maximum(0.0, np.nan_to_num(history_days, nan=0.0))
    q_missing = np.isnan(quality_coverage)
    q_clean = np.where(q_missing, 0.0, quality_coverage)
    p_err = np.maximum(0.0, past_errors_count.astype(float))

    return np.column_stack(
        [
            np.ones(len(hist), dtype=float),
            np.log1p(hist) / 4.0,
            q_clean,
            q_missing.astype(float),
            np.log1p(p_err) / 4.0,
        ]
    )


def _participant_equal_row_weights(participant_ids: pd.Series) -> np.ndarray:
    counts = participant_ids.value_counts()
    n_participants = len(counts)
    return participant_ids.map(lambda pid: 1.0 / (n_participants * counts[pid])).to_numpy(
        dtype=float
    )


def fit_fixed_personal_weight(
    val_df: pd.DataFrame,
    pop_pred_val: np.ndarray,
    personal_delta_val: np.ndarray,
    past_errors_val: np.ndarray,
    min_personal_errors: int,
) -> tuple[float, float]:
    """
    Section 12: Select fixed personal weight from 21 equally spaced grid values in [0.0, 1.0]
    minimizing equal-participant-weighted MSE strictly on validation data.
    """
    y_val = val_df["observed_target"].to_numpy(dtype=float)
    row_weights = _participant_equal_row_weights(val_df["participant_id"])
    active = (past_errors_val >= min_personal_errors).astype(float)

    grid = np.linspace(0.0, 1.0, 21)
    best_w = 0.0
    best_loss = float("inf")
    for w in grid:
        pred = pop_pred_val + (w * active) * personal_delta_val
        loss = float(np.sum(row_weights * (y_val - pred) ** 2))
        if loss < best_loss - 1e-12:
            best_loss = loss
            best_w = float(round(w, 4))
    return best_w, best_loss


def fit_adaptive_sigmoid_gate(
    val_df: pd.DataFrame,
    gate_X_val: np.ndarray,
    pop_pred_val: np.ndarray,
    personal_delta_val: np.ndarray,
    past_errors_val: np.ndarray,
    hybrid_config: HybridConfig,
) -> GateFitResult:
    """
    Section 10.3: Fit adaptive sigmoid gate coefficients beta ONLY on validation data
    using L-BFGS-B, bounds [-8, 8], equal-participant-weighted MSE + L2 penalty (0.01)
    on non-intercept weights beta[1:].
    """
    min_errors = int(hybrid_config.min_personal_errors)
    active = (past_errors_val >= min_errors).astype(float)

    # MODEL02 fallback: if no validation sample has enough personal errors to calibrate gate
    if len(val_df) == 0 or float(np.sum(active)) == 0.0:
        return GateFitResult(
            beta=np.zeros(5, dtype=float),
            success=False,
            message="تعداد خطاهای گذشتهٔ کافی در بخش اعتبارسنجی برای کالیبراسیون تابع سهم وجود ندارد؛ بازگشت به مدل جمعیتی (fallback).",
            val_loss=float("nan"),
            fallback_used=True,
        )

    y_val = val_df["observed_target"].to_numpy(dtype=float)
    row_weights = _participant_equal_row_weights(val_df["participant_id"])
    lam = float(hybrid_config.gate_penalty)
    bound = float(hybrid_config.gate_bound)
    bounds = [(-bound, bound)] * 5

    def objective_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        z = gate_X_val @ beta
        sig = expit(z)
        w_personal = active * sig
        pred = pop_pred_val + w_personal * personal_delta_val
        resid = pred - y_val

        mse_part = float(np.sum(row_weights * (resid**2)))
        reg_part = lam * float(np.sum(beta[1:] ** 2))
        loss = mse_part + reg_part

        # Analytical gradient
        d_loss_d_z = 2.0 * row_weights * resid * personal_delta_val * active * sig * (1.0 - sig)
        grad = gate_X_val.T @ d_loss_d_z
        grad[1:] += 2.0 * lam * beta[1:]
        return loss, grad

    x0 = np.zeros(5, dtype=float)
    res = minimize(
        objective_and_grad,
        x0=x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
    )

    beta_opt = np.asarray(res.x, dtype=float)
    if not np.all(np.isfinite(beta_opt)):
        return GateFitResult(
            beta=np.zeros(5, dtype=float),
            success=False,
            message="بهینه‌سازی تابع سهم مقدار غیرمتناهی تولید کرد؛ بازگشت امن به مدل جمعیتی.",
            val_loss=float("nan"),
            fallback_used=True,
        )

    return GateFitResult(
        beta=beta_opt,
        success=bool(res.success),
        message=str(res.message),
        val_loss=float(res.fun),
        fallback_used=False,
    )


def apply_adaptive_gate(
    gate_X: np.ndarray,
    beta: np.ndarray,
    past_errors_count: np.ndarray,
    min_personal_errors: int,
    fallback_zero: bool = False,
) -> np.ndarray:
    """Compute personal_weight = sigmoid(gate_X @ beta), forced to 0 when past_errors < min_personal_errors."""
    if fallback_zero:
        return np.zeros(len(past_errors_count), dtype=float)
    weights = expit(gate_X @ beta)
    weights = np.where(past_errors_count < min_personal_errors, 0.0, weights)
    return weights.astype(float)
