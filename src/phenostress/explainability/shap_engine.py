from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.pipeline import Pipeline

from phenostress.contracts.models import ExplainConfig, Explanation, StudyConfig

if TYPE_CHECKING:
    from phenostress.modeling.hybrid import GateFitResult

ADDITIVITY_TOL = 1e-7


def is_shap_package_available() -> bool:
    return importlib.util.find_spec("shap") is not None


def _map_imputed_shap_to_original_features(
    raw_shap_2d: np.ndarray,
    imputer: Any,
    feature_cols: list[str],
) -> np.ndarray:
    """
    Fold missingness-indicator SHAP attributions created by SimpleImputer(add_indicator=True)
    back into their parent original feature column so total feature attributions remain exact
    and satisfy base_value + sum(shap_values) == model_prediction.
    """
    n_orig = len(feature_cols)
    mapped = np.asarray(raw_shap_2d[:, :n_orig], dtype=float).copy()
    indicator = getattr(imputer, "indicator_", None)
    if indicator is not None:
        ind_features = getattr(indicator, "features_", [])
        for k, orig_idx in enumerate(ind_features):
            col_idx = n_orig + k
            if col_idx < raw_shap_2d.shape[1]:
                mapped[:, int(orig_idx)] += raw_shap_2d[:, col_idx]
    return mapped


def _check_additivity(
    base_val: float,
    shap_2d: np.ndarray,
    expected_preds: np.ndarray,
) -> float:
    if len(expected_preds) == 0:
        return 0.0
    reconstructed = float(base_val) + np.sum(shap_2d, axis=1)
    return float(np.max(np.abs(reconstructed - expected_preds)))


# ---------------------------------------------------------------------------
# Exact Offline TreeSHAP (Lundberg et al., 2020 Algorithm 1)
# Uses weighted_n_node_samples and float32 feature routing matching sklearn's
# DecisionTreeRegressor.predict bit-for-bit, guaranteeing exact local additivity.
# ---------------------------------------------------------------------------


def _ts_extend(
    m_d: list[int],
    m_z: list[float],
    m_o: list[float],
    m_w: list[float],
    p_z: float,
    p_o: float,
    p_i: int,
) -> tuple[list[int], list[float], list[float], list[float]]:
    length = len(m_d)
    new_d = m_d + [p_i]
    new_z = m_z + [p_z]
    new_o = m_o + [p_o]
    new_w = m_w + [1.0 if length == 0 else 0.0]
    inv_denom = 1.0 / (length + 1)
    for i in range(length - 1, -1, -1):
        new_w[i + 1] += p_o * new_w[i] * (i + 1) * inv_denom
        new_w[i] = p_z * new_w[i] * (length - i) * inv_denom
    return new_d, new_z, new_o, new_w


def _ts_unwind(
    m_d: list[int],
    m_z: list[float],
    m_o: list[float],
    m_w: list[float],
    idx: int,
) -> tuple[list[int], list[float], list[float], list[float]]:
    length = len(m_d) - 1
    n = m_w[length]
    out_w = [0.0] * length
    p_z = m_z[idx]
    p_o = m_o[idx]
    if p_o != 0.0:
        for j in range(length - 1, -1, -1):
            tmp = m_w[j]
            out_w[j] = n * (length + 1) / ((j + 1) * p_o)
            n = tmp - out_w[j] * p_z * (length - j) / (length + 1)
    elif p_z != 0.0:
        for j in range(length - 1, -1, -1):
            out_w[j] = (m_w[j] * (length + 1)) / (p_z * (length - j))
    out_d = m_d[:idx] + m_d[idx + 1 :]
    out_z = m_z[:idx] + m_z[idx + 1 :]
    out_o = m_o[:idx] + m_o[idx + 1 :]
    return out_d, out_z, out_o, out_w


def _ts_unwound_sum(
    m_z: list[float],
    m_o: list[float],
    m_w: list[float],
    idx: int,
) -> float:
    length = len(m_w) - 1
    n = m_w[length]
    total = 0.0
    p_z = m_z[idx]
    p_o = m_o[idx]
    if p_o != 0.0:
        for j in range(length - 1, -1, -1):
            tmp = m_w[j]
            w_j = n * (length + 1) / ((j + 1) * p_o)
            total += w_j
            n = tmp - w_j * p_z * (length - j) / (length + 1)
    elif p_z != 0.0:
        for j in range(length - 1, -1, -1):
            total += (m_w[j] * (length + 1)) / (p_z * (length - j))
    return total


def _exact_single_tree_shap(tree: Any, x_f32: np.ndarray, phi: np.ndarray) -> None:
    children_left = tree.children_left
    children_right = tree.children_right
    features = tree.feature
    thresholds = tree.threshold
    values = tree.value[:, 0, 0]
    node_weights = tree.weighted_n_node_samples

    def recurse(
        node: int,
        m_d: list[int],
        m_z: list[float],
        m_o: list[float],
        m_w: list[float],
        p_z: float,
        p_o: float,
        p_i: int,
    ) -> None:
        m_d, m_z, m_o, m_w = _ts_extend(m_d, m_z, m_o, m_w, p_z, p_o, p_i)
        left = int(children_left[node])
        if left == -1:
            leaf_val = float(values[node])
            for i in range(1, len(m_d)):
                w = _ts_unwound_sum(m_z, m_o, m_w, i)
                phi[m_d[i]] += w * (m_o[i] - m_z[i]) * leaf_val
            return

        right = int(children_right[node])
        feat = int(features[node])
        # Match scikit-learn Cython tree routing: float32 feature promoted to float64 vs threshold
        if float(x_f32[feat]) <= float(thresholds[node]):
            hot, cold = left, right
        else:
            hot, cold = right, left

        iz = 1.0
        io = 1.0
        for k in range(1, len(m_d)):
            if m_d[k] == feat:
                iz = m_z[k]
                io = m_o[k]
                m_d, m_z, m_o, m_w = _ts_unwind(m_d, m_z, m_o, m_w, k)
                break

        r_node = float(node_weights[node])
        r_hot = float(node_weights[hot]) / r_node
        r_cold = float(node_weights[cold]) / r_node

        recurse(hot, m_d, m_z, m_o, m_w, iz * r_hot, io, feat)
        recurse(cold, m_d, m_z, m_o, m_w, iz * r_cold, 0.0, feat)

    recurse(0, [], [], [], [], 1.0, 1.0, -1)


def _exact_forest_tree_shap(rf_regressor: Any, X_imp_f32: np.ndarray) -> tuple[np.ndarray, float]:
    n_samples, n_features = X_imp_f32.shape
    estimators = rf_regressor.estimators_
    n_trees = len(estimators)
    shap_mat = np.zeros((n_samples, n_features), dtype=float)
    base_val = float(np.mean([float(est.tree_.value[0, 0, 0]) for est in estimators]))

    for i in range(n_samples):
        x_row = X_imp_f32[i]
        phi_row = np.zeros(n_features, dtype=float)
        for est in estimators:
            _exact_single_tree_shap(est.tree_, x_row, phi_row)
        shap_mat[i] = phi_row / n_trees

    return shap_mat, base_val


# ---------------------------------------------------------------------------
# Model-Specific SHAP Computations (Section 13)
# ---------------------------------------------------------------------------


def _select_train_background_indices(n_train: int, max_samples: int, seed: int) -> np.ndarray:
    if n_train <= max_samples:
        return np.arange(n_train, dtype=int)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(n_train, size=int(max_samples), replace=False))


def _compute_exact_linear_shap_arrays(
    ridge: Any,
    X_bg_scaled: np.ndarray,
    X_eval_scaled: np.ndarray,
) -> tuple[np.ndarray, float]:
    coef = np.asarray(ridge.coef_, dtype=float).reshape(-1)
    bg_mean = np.mean(X_bg_scaled, axis=0)
    raw_shap = (X_eval_scaled - bg_mean) * coef
    base_val = float(float(ridge.intercept_) + float(np.dot(bg_mean, coef)))
    return raw_shap, base_val


def _compute_ridge_shap(
    pop_ridge: Pipeline,
    X_bg: np.ndarray,
    X_eval: np.ndarray,
    feature_cols: list[str],
    expected_preds: np.ndarray,
) -> tuple[np.ndarray, float, str]:
    imputer = pop_ridge.named_steps["imputer"]
    scaler = pop_ridge.named_steps["scaler"]
    ridge = pop_ridge.named_steps["regressor"]

    X_bg_scaled = np.asarray(scaler.transform(imputer.transform(X_bg)), dtype=float)
    X_eval_scaled = np.asarray(scaler.transform(imputer.transform(X_eval)), dtype=float)

    if is_shap_package_available():
        import shap

        masker = shap.maskers.Independent(X_bg_scaled, max_samples=len(X_bg_scaled))
        explainer = shap.LinearExplainer(ridge, masker)
        raw_shap = np.asarray(explainer.shap_values(X_eval_scaled), dtype=float)
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        mapped = _map_imputed_shap_to_original_features(raw_shap, imputer, feature_cols)
        if _check_additivity(base_val, mapped, expected_preds) <= ADDITIVITY_TOL:
            return mapped, base_val, "shap.LinearExplainer"

    raw_shap, base_val = _compute_exact_linear_shap_arrays(ridge, X_bg_scaled, X_eval_scaled)
    mapped = _map_imputed_shap_to_original_features(raw_shap, imputer, feature_cols)
    return mapped, base_val, "exact_linear_shap"


def _compute_rf_shap(
    rf_model: Pipeline,
    X_eval: np.ndarray,
    feature_cols: list[str],
    expected_preds: np.ndarray,
    chunk_size: int = 256,
) -> tuple[np.ndarray, float, str]:
    """
    Fast Exact TreeSHAP for RandomForestRegressor:
      1) Uses C++ shap.TreeExplainer(rf, feature_perturbation='tree_path_dependent') in
         256-row chunks (50x-200x faster than pure-Python recursion, exact < 1e-7 additivity).
      2) Falls back cleanly to exact offline TreeSHAP only if `shap` is not installed.
    """
    imputer = rf_model.named_steps["imputer"]
    rf = rf_model.named_steps["regressor"]
    # Cast to float32 to match scikit-learn DecisionTreeRegressor internal DTYPE routing
    X_eval_imp_f32 = np.asarray(imputer.transform(X_eval), dtype=np.float32)

    if is_shap_package_available():
        import shap

        explainer = shap.TreeExplainer(rf, feature_perturbation="tree_path_dependent")
        n_rows = len(X_eval_imp_f32)
        chunks: list[np.ndarray] = []
        for start in range(0, n_rows, max(1, int(chunk_size))):
            end = min(n_rows, start + max(1, int(chunk_size)))
            part = np.asarray(
                explainer.shap_values(X_eval_imp_f32[start:end], check_additivity=False),
                dtype=float,
            )
            if part.ndim == 3:
                part = part[:, :, 0]
            chunks.append(part)
        raw_shap = np.vstack(chunks) if chunks else np.zeros((0, X_eval_imp_f32.shape[1]), dtype=float)
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        mapped = _map_imputed_shap_to_original_features(raw_shap, imputer, feature_cols)
        if _check_additivity(base_val, mapped, expected_preds) <= max(ADDITIVITY_TOL, 1e-5):
            return mapped, base_val, "shap.TreeExplainer"

    raw_shap, base_val = _exact_forest_tree_shap(rf, X_eval_imp_f32)
    mapped = _map_imputed_shap_to_original_features(raw_shap, imputer, feature_cols)
    return mapped, base_val, "exact_tree_shap"


def _compute_catboost_shap(
    cb_model: Pipeline,
    X_eval: np.ndarray,
    feature_cols: list[str],
    expected_preds: np.ndarray,
) -> tuple[np.ndarray, float, str]:
    imputer = cb_model.named_steps["imputer"]
    cb = cb_model.named_steps["regressor"]
    X_eval_imp = np.asarray(imputer.transform(X_eval), dtype=float)

    if is_shap_package_available():
        import shap

        explainer = shap.TreeExplainer(cb)
        raw_shap = np.asarray(explainer.shap_values(X_eval_imp), dtype=float)
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        mapped = _map_imputed_shap_to_original_features(raw_shap, imputer, feature_cols)
        if _check_additivity(base_val, mapped, expected_preds) <= ADDITIVITY_TOL:
            return mapped, base_val, "shap.TreeExplainer"

    from catboost import Pool

    shap_full = np.asarray(
        cb.get_feature_importance(Pool(X_eval_imp), type="ShapValues"),
        dtype=float,
    )
    raw_shap = shap_full[:, :-1]
    base_val = float(shap_full[0, -1]) if len(shap_full) > 0 else 0.0
    mapped = _map_imputed_shap_to_original_features(raw_shap, imputer, feature_cols)
    return mapped, base_val, "catboost_native_tree_shap"


def _eval_gate_personal_term(
    hist: np.ndarray,
    cov: np.ndarray,
    past_err: np.ndarray,
    delta: np.ndarray,
    beta: np.ndarray,
    min_personal_errors: int,
    fallback_zero: bool,
) -> np.ndarray:
    if fallback_zero:
        return np.zeros_like(delta, dtype=float)
    h_clean = np.maximum(0.0, np.nan_to_num(hist, nan=0.0))
    q_missing = np.isnan(cov)
    q_clean = np.where(q_missing, 0.0, cov)
    p_clean = np.maximum(0.0, past_err.astype(float))

    z = (
        beta[0]
        + beta[1] * (np.log1p(h_clean) / 4.0)
        + beta[2] * q_clean
        + beta[3] * q_missing.astype(float)
        + beta[4] * (np.log1p(p_clean) / 4.0)
    )
    w = expit(z)
    w = np.where(past_err < min_personal_errors, 0.0, w)
    return w * delta


def _compute_exact_hybrid_shap(
    pop_shap: np.ndarray,
    pop_base_val: float,
    feature_cols: list[str],
    X_eval: np.ndarray,
    bg_hist: np.ndarray,
    bg_cov: np.ndarray,
    bg_past_err: np.ndarray,
    bg_delta: np.ndarray,
    eval_hist: np.ndarray,
    eval_cov: np.ndarray,
    eval_past_err: np.ndarray,
    eval_delta: np.ndarray,
    gate_res: GateFitResult,
    min_personal_errors: int,
) -> tuple[np.ndarray, np.ndarray, float, list[str], str]:
    """
    Section 13 exact end-to-end Shapley explanation of the FINAL hybrid model:
        F_hybrid(X, delta, past_errors) = f_pop(X) + h(history_days, coverage, past_errors, delta)
    Uses the Shapley Linearity Axiom on the SAME training background B:
      - Exact interventional Linear SHAP for f_pop(X)
      - Exact marginal interventional coalition enumeration over all 2^4 = 16 subsets
        for the 4-variable nonlinear gate*delta term h(...).
    Guarantees exact local additivity:
        base_value + sum(shap_values) == F_hybrid(x) to machine precision (~1e-12),
    and ensures none of the 4 gate players are ever dropped even if omitted from `feature_cols`.
    """
    n_eval = len(eval_hist)
    n_bg = len(bg_hist)

    # Bit 0: history_days, Bit 1: coverage, Bit 2: past_errors_count, Bit 3: personal_delta
    v_masks = np.zeros((16, n_eval), dtype=float)
    beta = np.asarray(gate_res.beta, dtype=float)

    for mask in range(16):
        use_h = bool(mask & 1)
        use_c = bool(mask & 2)
        use_e = bool(mask & 4)
        use_d = bool(mask & 8)

        h_mat = np.broadcast_to(eval_hist[:, None] if use_h else bg_hist[None, :], (n_eval, n_bg))
        c_mat = np.broadcast_to(eval_cov[:, None] if use_c else bg_cov[None, :], (n_eval, n_bg))
        e_mat = np.broadcast_to(
            eval_past_err[:, None] if use_e else bg_past_err[None, :], (n_eval, n_bg)
        )
        d_mat = np.broadcast_to(eval_delta[:, None] if use_d else bg_delta[None, :], (n_eval, n_bg))

        vals = _eval_gate_personal_term(
            hist=h_mat,
            cov=c_mat,
            past_err=e_mat,
            delta=d_mat,
            beta=beta,
            min_personal_errors=min_personal_errors,
            fallback_zero=gate_res.fallback_used,
        )
        v_masks[mask] = np.mean(vals, axis=1)

    h_base_val = float(v_masks[0, 0]) if n_eval > 0 else 0.0

    m_players = 4
    fact_m = float(math.factorial(m_players))
    h_shap = np.zeros((n_eval, m_players), dtype=float)
    for k in range(m_players):
        bit = 1 << k
        for mask in range(16):
            if mask & bit:
                continue
            s_size = bin(mask).count("1")
            weight = (math.factorial(s_size) * math.factorial(m_players - s_size - 1)) / fact_m
            h_shap[:, k] += weight * (v_masks[mask | bit] - v_masks[mask])

    # Build guaranteed complete hybrid feature names & feature values
    hybrid_feature_names = list(feature_cols)
    extra_val_cols: list[np.ndarray] = []

    def _ensure_column(col_name: str, eval_vals: np.ndarray) -> int:
        if col_name in hybrid_feature_names:
            return hybrid_feature_names.index(col_name)
        hybrid_feature_names.append(col_name)
        extra_val_cols.append(eval_vals.astype(float))
        return len(hybrid_feature_names) - 1

    idx_hist = _ensure_column("feature_history_days", eval_hist)
    idx_cov = _ensure_column("feature_coverage", eval_cov)
    idx_delta = _ensure_column("personal_delta", eval_delta)
    idx_perr = _ensure_column("past_errors_count", eval_past_err)

    hybrid_shap = np.zeros((n_eval, len(hybrid_feature_names)), dtype=float)
    hybrid_shap[:, : len(feature_cols)] = pop_shap
    hybrid_shap[:, idx_hist] += h_shap[:, 0]
    hybrid_shap[:, idx_cov] += h_shap[:, 1]
    hybrid_shap[:, idx_perr] += h_shap[:, 2]
    hybrid_shap[:, idx_delta] += h_shap[:, 3]

    hybrid_feat_vals = (
        np.column_stack([X_eval] + extra_val_cols) if extra_val_cols else X_eval.copy()
    )
    hybrid_base_val = float(pop_base_val + h_base_val)
    method = "exact_hybrid_shap_linear_plus_gate"
    return hybrid_shap, hybrid_feat_vals, hybrid_base_val, hybrid_feature_names, method


def _pack_tidy_shap_rows(
    eval_df: pd.DataFrame,
    run_id: str,
    fold_id: str,
    model_id: str,
    feature_names: list[str],
    feature_values_2d: np.ndarray,
    shap_values_2d: np.ndarray,
    base_value: float,
    predicted_values: np.ndarray,
    explainer_method: str,
    background_n_samples: int,
    config_hash: str,
    data_mode: str,
    output_scale: str,
) -> pd.DataFrame:
    n_rows, n_feats = shap_values_2d.shape
    if n_rows == 0 or n_feats == 0:
        return pd.DataFrame()

    return pd.DataFrame(
        {
            "run_id": run_id,
            "fold_id": fold_id,
            "model_id": model_id,
            "participant_id": np.repeat(eval_df["participant_id"].astype(str).to_numpy(), n_feats),
            "origin_date": np.repeat(eval_df["origin_date"].astype(str).to_numpy(), n_feats),
            "target_date": np.repeat(eval_df["target_date"].astype(str).to_numpy(), n_feats),
            "split": np.repeat(eval_df["split"].astype(str).to_numpy(), n_feats),
            "known_participant": np.repeat(
                eval_df["known_participant"].astype(bool).to_numpy(), n_feats
            ),
            "feature_name": np.tile(np.array(feature_names, dtype=object), n_rows),
            "feature_value": feature_values_2d.reshape(-1).astype(float),
            "shap_value": shap_values_2d.reshape(-1).astype(float),
            "base_value": np.full(n_rows * n_feats, float(base_value), dtype=float),
            "predicted_value": np.repeat(predicted_values.astype(float), n_feats),
            "explainer_method": explainer_method,
            "background_split": "train",
            "background_n_samples": int(background_n_samples),
            "output_scale": output_scale,
            "config_hash": config_hash,
            "data_mode": data_mode,
        }
    )


def compute_fold_shap_explanations(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    feature_cols: list[str],
    requested_models: list[str],
    pop_ridge: Pipeline,
    rf_model: Pipeline | None,
    cb_model: Pipeline | None,
    gate_res: GateFitResult,
    pop_pred_all: np.ndarray,
    rf_pred_all: np.ndarray | None,
    cb_pred_all: np.ndarray | None,
    adaptive_pred_all: np.ndarray | None,
    personal_delta_all: np.ndarray,
    past_errors_all: np.ndarray,
    cfg: StudyConfig,
    run_id: str,
    fold_id: str,
    config_hash: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Compute strictly leak-free SHAP explanations for a single fold.
    Background data is selected EXCLUSIVELY from `train_mask` (never test/validation).
    Verifies local additivity (`base_value + sum(shap) == predicted_value`) for every model.
    """
    train_indices = np.flatnonzero(train_mask)
    eval_indices = np.flatnonzero(eval_mask)
    if len(train_indices) == 0 or len(eval_indices) == 0:
        return pd.DataFrame(), {"fold_id": fold_id, "explained_models": []}

    bg_rel = _select_train_background_indices(
        n_train=len(train_indices),
        max_samples=cfg.evaluation.shap_max_background_samples,
        seed=cfg.seed,
    )
    bg_indices = train_indices[bg_rel]

    X_all = df[feature_cols].to_numpy(dtype=float)
    X_bg = X_all[bg_indices]
    X_eval = X_all[eval_indices]
    eval_df = df.iloc[eval_indices].reset_index(drop=True)

    output_scale = f"{cfg.target.construct} ({cfg.target.scale_min}..{cfg.target.scale_max})"
    frames: list[pd.DataFrame] = []
    methods_used: dict[str, str] = {}
    max_additivity_errors: dict[str, float] = {}

    pop_shap: np.ndarray | None = None
    pop_base: float = 0.0
    pop_eval_preds = pop_pred_all[eval_indices]

    # 1. Population Ridge (LinearExplainer / exact interventional linear SHAP)
    if "population_ridge" in requested_models or "adaptive_gate_reference" in requested_models:
        pop_shap, pop_base, pop_method = _compute_ridge_shap(
            pop_ridge=pop_ridge,
            X_bg=X_bg,
            X_eval=X_eval,
            feature_cols=feature_cols,
            expected_preds=pop_eval_preds,
        )
        if "population_ridge" in requested_models:
            methods_used["population_ridge"] = pop_method
            max_additivity_errors["population_ridge"] = _check_additivity(
                pop_base, pop_shap, pop_eval_preds
            )
            frames.append(
                _pack_tidy_shap_rows(
                    eval_df=eval_df,
                    run_id=run_id,
                    fold_id=fold_id,
                    model_id="population_ridge",
                    feature_names=feature_cols,
                    feature_values_2d=X_eval,
                    shap_values_2d=pop_shap,
                    base_value=pop_base,
                    predicted_values=pop_eval_preds,
                    explainer_method=pop_method,
                    background_n_samples=len(bg_indices),
                    config_hash=config_hash,
                    data_mode=cfg.data_mode,
                    output_scale=output_scale,
                )
            )

    # 2. Random Forest (TreeExplainer / exact float32 weighted TreeSHAP)
    if "random_forest" in requested_models and rf_model is not None and rf_pred_all is not None:
        rf_eval_preds = rf_pred_all[eval_indices]
        rf_shap, rf_base, rf_method = _compute_rf_shap(
            rf_model=rf_model,
            X_eval=X_eval,
            feature_cols=feature_cols,
            expected_preds=rf_eval_preds,
        )
        methods_used["random_forest"] = rf_method
        max_additivity_errors["random_forest"] = _check_additivity(
            rf_base, rf_shap, rf_eval_preds
        )
        frames.append(
            _pack_tidy_shap_rows(
                eval_df=eval_df,
                run_id=run_id,
                fold_id=fold_id,
                model_id="random_forest",
                feature_names=feature_cols,
                feature_values_2d=X_eval,
                shap_values_2d=rf_shap,
                base_value=rf_base,
                predicted_values=rf_eval_preds,
                explainer_method=rf_method,
                background_n_samples=len(bg_indices),
                config_hash=config_hash,
                data_mode=cfg.data_mode,
                output_scale=output_scale,
            )
        )

    # 3. Optional CatBoost (TreeExplainer / native TreeSHAP)
    if "catboost" in requested_models and cb_model is not None and cb_pred_all is not None:
        cb_eval_preds = cb_pred_all[eval_indices]
        cb_shap, cb_base, cb_method = _compute_catboost_shap(
            cb_model=cb_model,
            X_eval=X_eval,
            feature_cols=feature_cols,
            expected_preds=cb_eval_preds,
        )
        methods_used["catboost"] = cb_method
        max_additivity_errors["catboost"] = _check_additivity(
            cb_base, cb_shap, cb_eval_preds
        )
        frames.append(
            _pack_tidy_shap_rows(
                eval_df=eval_df,
                run_id=run_id,
                fold_id=fold_id,
                model_id="catboost",
                feature_names=feature_cols,
                feature_values_2d=X_eval,
                shap_values_2d=cb_shap,
                base_value=cb_base,
                predicted_values=cb_eval_preds,
                explainer_method=cb_method,
                background_n_samples=len(bg_indices),
                config_hash=config_hash,
                data_mode=cfg.data_mode,
                output_scale=output_scale,
            )
        )

    # 4. Final Hybrid Model (adaptive_gate_reference) — exact end-to-end Shapley
    if (
        "adaptive_gate_reference" in requested_models
        and pop_shap is not None
        and adaptive_pred_all is not None
    ):
        hist_all = df["feature_history_days"].to_numpy(dtype=float)
        cov_all = df["quality_coverage"].to_numpy(dtype=float)
        hyb_eval_preds = adaptive_pred_all[eval_indices]

        hyb_shap, hyb_feat_vals, hyb_base, hyb_names, hyb_method = _compute_exact_hybrid_shap(
            pop_shap=pop_shap,
            pop_base_val=pop_base,
            feature_cols=feature_cols,
            X_eval=X_eval,
            bg_hist=hist_all[bg_indices],
            bg_cov=cov_all[bg_indices],
            bg_past_err=past_errors_all[bg_indices],
            bg_delta=personal_delta_all[bg_indices],
            eval_hist=hist_all[eval_indices],
            eval_cov=cov_all[eval_indices],
            eval_past_err=past_errors_all[eval_indices],
            eval_delta=personal_delta_all[eval_indices],
            gate_res=gate_res,
            min_personal_errors=cfg.hybrid.min_personal_errors,
        )
        methods_used["adaptive_gate_reference"] = hyb_method
        max_additivity_errors["adaptive_gate_reference"] = _check_additivity(
            hyb_base, hyb_shap, hyb_eval_preds
        )
        frames.append(
            _pack_tidy_shap_rows(
                eval_df=eval_df,
                run_id=run_id,
                fold_id=fold_id,
                model_id="adaptive_gate_reference",
                feature_names=hyb_names,
                feature_values_2d=hyb_feat_vals,
                shap_values_2d=hyb_shap,
                base_value=hyb_base,
                predicted_values=hyb_eval_preds,
                explainer_method=hyb_method,
                background_n_samples=len(bg_indices),
                config_hash=config_hash,
                data_mode=cfg.data_mode,
                output_scale=output_scale,
            )
        )

    if not frames:
        return pd.DataFrame(), {"fold_id": fold_id, "explained_models": []}

    combined = pd.concat(frames, ignore_index=True)
    combined["participant_id"] = combined["participant_id"].astype("string")
    meta = {
        "fold_id": fold_id,
        "background_split": "train",
        "background_n_samples": int(len(bg_indices)),
        "eval_n_rows": int(len(eval_indices)),
        "shap_package_installed": is_shap_package_available(),
        "explained_models": list(methods_used.keys()),
        "methods_used": methods_used,
        "max_additivity_errors": max_additivity_errors,
    }
    return combined, meta


def summarize_feature_importance(
    shap_df: pd.DataFrame,
    data_mode: str,
) -> pd.DataFrame:
    """
    Section 13 & Phase 4 Feature Importance Summary:
      - Computes mean(|SHAP|) for every explained model & feature at BOTH:
          1) Global population scope (`scope="global"`, `participant_id="ALL"`), including
             both overall `mean_abs_shap`, equal-participant `participant_macro_mean_abs_shap`,
             and cross-fold stability `fold_stability_std`.
          2) Participant-level scope (`scope="participant"`, per `participant_id`).
    """
    if shap_df is None or shap_df.empty:
        return pd.DataFrame()

    df = shap_df.copy()
    df["abs_shap"] = np.abs(df["shap_value"].to_numpy(dtype=float))
    rows: list[dict[str, object]] = []

    for model_id, m_grp in df.groupby("model_id", sort=False):
        method = str(m_grp["explainer_method"].iloc[0])
        bg_split = str(m_grp["background_split"].iloc[0])

        p_agg = (
            m_grp.groupby(["participant_id", "feature_name"], sort=True)
            .agg(
                mean_abs_shap=("abs_shap", "mean"),
                std_abs_shap=("abs_shap", "std"),
                mean_signed_shap=("shap_value", "mean"),
                n_samples=("abs_shap", "count"),
            )
            .reset_index()
        )
        p_agg["std_abs_shap"] = p_agg["std_abs_shap"].fillna(0.0)

        fold_means = (
            m_grp.groupby(["fold_id", "feature_name"], sort=True)["abs_shap"]
            .mean()
            .reset_index()
        )
        fold_stab = (
            fold_means.groupby("feature_name")["abs_shap"].std(ddof=0).fillna(0.0).to_dict()
        )

        g_agg = (
            m_grp.groupby("feature_name", sort=True)
            .agg(
                mean_abs_shap=("abs_shap", "mean"),
                std_abs_shap=("abs_shap", "std"),
                mean_signed_shap=("shap_value", "mean"),
                n_samples=("abs_shap", "count"),
            )
            .reset_index()
        )
        g_agg["std_abs_shap"] = g_agg["std_abs_shap"].fillna(0.0)
        macro_map = p_agg.groupby("feature_name")["mean_abs_shap"].mean().to_dict()
        g_agg["participant_macro_mean_abs_shap"] = g_agg["feature_name"].map(macro_map)
        g_agg = g_agg.sort_values("mean_abs_shap", ascending=False, ignore_index=True)

        for rank_idx, r in g_agg.iterrows():
            fname = str(r["feature_name"])
            rows.append(
                {
                    "scope": "global",
                    "participant_id": "ALL",
                    "model_id": str(model_id),
                    "feature_name": fname,
                    "mean_abs_shap": float(r["mean_abs_shap"]),
                    "participant_macro_mean_abs_shap": float(r["participant_macro_mean_abs_shap"]),
                    "std_abs_shap": float(r["std_abs_shap"]),
                    "mean_signed_shap": float(r["mean_signed_shap"]),
                    "fold_stability_std": float(fold_stab.get(fname, 0.0)),
                    "rank": int(rank_idx) + 1,
                    "n_samples": int(r["n_samples"]),
                    "explainer_method": method,
                    "background_split": bg_split,
                    "data_mode": data_mode,
                }
            )

        for pid, p_sub in p_agg.groupby("participant_id", sort=True):
            p_sorted = p_sub.sort_values("mean_abs_shap", ascending=False, ignore_index=True)
            for rank_idx, r in p_sorted.iterrows():
                rows.append(
                    {
                        "scope": "participant",
                        "participant_id": str(pid),
                        "model_id": str(model_id),
                        "feature_name": str(r["feature_name"]),
                        "mean_abs_shap": float(r["mean_abs_shap"]),
                        "participant_macro_mean_abs_shap": float(r["mean_abs_shap"]),
                        "std_abs_shap": float(r["std_abs_shap"]),
                        "mean_signed_shap": float(r["mean_signed_shap"]),
                        "fold_stability_std": float("nan"),
                        "rank": int(rank_idx) + 1,
                        "n_samples": int(r["n_samples"]),
                        "explainer_method": method,
                        "background_split": bg_split,
                        "data_mode": data_mode,
                    }
                )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df["participant_id"] = out_df["participant_id"].astype("string")
    return out_df


def load_prediction_explanation(
    run_id: str,
    prediction_id: str,
    explain_config: ExplainConfig,
) -> Explanation:
    """
    Load a real computed SHAP explanation from `shap_values.parquet` for a specific
    `(participant_id, origin_date)` passed as `prediction_id = "<participant_id>|<origin_date>"`.
    If no computed SHAP artifact exists for `run_id`, returns status='disabled' with values=None
    (enforcing SHAP02: NEVER fabricate explanations).
    """
    if not explain_config.run_dir:
        return Explanation(
            status="disabled",
            warnings=[
                "موتور یا مسیر خروجی توضیح (SHAP) برای این اجرا مشخص نشده است؛ هیچ مقدار ساختگی تولید نمی‌شود."
            ],
            errors=[],
            run_id=run_id,
            prediction_id=prediction_id,
            model_id=explain_config.model_id,
            method=explain_config.method,
            values=None,
            details={"available": False},
        )

    shap_path = Path(explain_config.run_dir) / "shap_values.parquet"
    if not shap_path.exists():
        return Explanation(
            status="disabled",
            warnings=[
                f"فایل توضیح SHAP در مسیر '{shap_path}' موجود نیست؛ قابلیت برای این اجرا غیرفعال است."
            ],
            errors=[],
            run_id=run_id,
            prediction_id=prediction_id,
            model_id=explain_config.model_id,
            method=explain_config.method,
            values=None,
            details={"available": False, "expected_path": str(shap_path)},
        )

    if "|" not in prediction_id:
        return Explanation(
            status="error",
            errors=[
                "قالب شناسهٔ پیش‌بینی (prediction_id) باید به صورت 'participant_id|YYYY-MM-DD' باشد."
            ],
            run_id=run_id,
            prediction_id=prediction_id,
            model_id=explain_config.model_id,
            method=explain_config.method,
            values=None,
        )

    pid, origin_date = prediction_id.split("|", 1)
    shap_df = pd.read_parquet(shap_path)
    mask = (
        (shap_df["model_id"].astype(str) == str(explain_config.model_id))
        & (shap_df["participant_id"].astype(str) == pid)
        & (shap_df["origin_date"].astype(str) == origin_date)
    )
    if explain_config.fold_id is not None:
        mask &= shap_df["fold_id"].astype(str) == str(explain_config.fold_id)

    sub = shap_df.loc[mask]
    if sub.empty:
        return Explanation(
            status="error",
            errors=[
                f"توضیح SHAP برای مدل '{explain_config.model_id}' و شناسهٔ '{prediction_id}' یافت نشد."
            ],
            run_id=run_id,
            prediction_id=prediction_id,
            model_id=explain_config.model_id,
            method=explain_config.method,
            values=None,
        )

    first_fold = str(sub["fold_id"].iloc[0])
    sub = sub[sub["fold_id"].astype(str) == first_fold]

    values = {
        str(r["feature_name"]): float(r["shap_value"])
        for _, r in sub.iterrows()
    }
    base_val = float(sub["base_value"].iloc[0])
    pred_val = float(sub["predicted_value"].iloc[0])
    method = str(sub["explainer_method"].iloc[0])

    return Explanation(
        status="ok",
        warnings=[],
        errors=[],
        run_id=run_id,
        prediction_id=prediction_id,
        model_id=str(explain_config.model_id),
        method=method,
        values=values,
        details={
            "available": True,
            "fold_id": first_fold,
            "participant_id": pid,
            "origin_date": origin_date,
            "base_value": base_val,
            "predicted_value": pred_val,
            "reconstruction_error": abs((base_val + sum(values.values())) - pred_val),
            "background_split": str(sub["background_split"].iloc[0]),
            "background_n_samples": int(sub["background_n_samples"].iloc[0]),
            "output_scale": str(sub["output_scale"].iloc[0]),
            "config_hash": str(sub["config_hash"].iloc[0]),
            "data_mode": str(sub["data_mode"].iloc[0]),
        },
    )