from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phenostress.contracts.models import HybridConfig


def is_catboost_available() -> bool:
    return importlib.util.find_spec("catboost") is not None


def compute_equal_participant_weights(participant_ids: pd.Series) -> np.ndarray:
    """
    Assign sample weights so each participant has equal total weight, normalized so
    sum(weights) == len(participant_ids) to keep Ridge L2 regularization scale invariant.
    """
    n_total = len(participant_ids)
    if n_total == 0:
        return np.array([], dtype=float)
    counts = participant_ids.value_counts()
    n_participants = len(counts)
    weights = participant_ids.map(lambda pid: n_total / (n_participants * counts[pid])).to_numpy(
        dtype=float
    )
    return weights


def build_population_ridge_pipeline(ridge_alpha: float) -> Pipeline:
    """Section 10.1 reference population Ridge pipeline."""
    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=0.0,
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=float(ridge_alpha))),
        ]
    )


def fit_population_ridge(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    ridge_alpha: float,
) -> Pipeline:
    X_train = train_df[feature_columns].to_numpy(dtype=float)
    y_train = train_df["observed_target"].to_numpy(dtype=float)
    sample_weights = compute_equal_participant_weights(train_df["participant_id"])

    pipe = build_population_ridge_pipeline(ridge_alpha=ridge_alpha)
    pipe.fit(X_train, y_train, regressor__sample_weight=sample_weights)
    return pipe


def fit_random_forest_baseline(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    hybrid_config: HybridConfig,
    seed: int,
) -> Pipeline:
    """Section 12 Random Forest baseline: 80 trees, max_depth=5, min_samples_leaf=8."""
    X_train = train_df[feature_columns].to_numpy(dtype=float)
    y_train = train_df["observed_target"].to_numpy(dtype=float)
    sample_weights = compute_equal_participant_weights(train_df["participant_id"])

    pipe = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=0.0,
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=int(hybrid_config.rf_n_estimators),
                    max_depth=int(hybrid_config.rf_max_depth),
                    min_samples_leaf=int(hybrid_config.rf_min_samples_leaf),
                    random_state=int(seed),
                    n_jobs=1,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train, regressor__sample_weight=sample_weights)
    return pipe


def fit_catboost_baseline(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    hybrid_config: HybridConfig,
    seed: int,
) -> Pipeline:
    """
    Section 12 optional CatBoost baseline: 150 iterations, depth=4, learning_rate=0.05,
    equal participant weights, deterministic CPU execution.
    Raises ImportError cleanly if catboost is not installed.
    """
    from catboost import CatBoostRegressor

    X_train = train_df[feature_columns].to_numpy(dtype=float)
    y_train = train_df["observed_target"].to_numpy(dtype=float)
    sample_weights = compute_equal_participant_weights(train_df["participant_id"])

    pipe = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=0.0,
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
            (
                "regressor",
                CatBoostRegressor(
                    iterations=int(hybrid_config.catboost_iterations),
                    depth=int(hybrid_config.catboost_depth),
                    learning_rate=float(hybrid_config.catboost_learning_rate),
                    random_seed=int(seed),
                    loss_function="RMSE",
                    verbose=0,
                    allow_writing_files=False,
                    thread_count=1,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train, regressor__sample_weight=sample_weights)
    return pipe


def predict_persistence(df: pd.DataFrame) -> np.ndarray:
    """Baseline: today's observed stress predicts tomorrow (NaN if missing; never zero-imputed)."""
    return df["feature_stress_today"].to_numpy(dtype=float)


def predict_rolling_mean_7d(df: pd.DataFrame) -> np.ndarray:
    """Baseline: 7-day causal rolling mean predicts tomorrow (NaN if missing)."""
    return df["feature_stress_mean7"].to_numpy(dtype=float)
