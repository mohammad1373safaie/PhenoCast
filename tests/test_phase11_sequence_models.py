from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phenostress.modeling.sequence_models import (
    SequenceModelConfig,
    build_causal_sequences,
    run_phase11_sequence_benchmark,
    train_and_predict_sequence_model,
)


def _make_mini_panel(n_participants: int = 6, n_days: int = 35) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2026-01-01", periods=n_days, freq="D").strftime("%Y-%m-%d")
    rows = []
    for p in range(n_participants):
        pid = f"{p + 1:03d}"
        bias = (p - n_participants / 2.0) * 0.7
        prev_s = 4.0 + bias
        for dt in dates:
            sleep_h = float(np.clip(7.0 + rng.normal(0, 0.9), 4.0, 10.0))
            night_u = float(max(0.0, 3.0 - 0.5 * (sleep_h - 7.0) + rng.normal(0, 0.8)))
            stress = float(np.clip(0.5 * prev_s + 0.5 * (4.0 + bias + 0.3 * night_u) + rng.normal(0, 0.3), 0.0, 10.0))
            prev_s = stress
            rows.append(
                {
                    "participant_id": pid,
                    "date": dt,
                    "stress": stress,
                    "quality_coverage": 0.85,
                    "feature_sleep_hours": sleep_h,
                    "feature_night_unlock_num": night_u,
                }
            )
    return pd.DataFrame(rows)


def test_causal_sequence_builder_shape_mask_and_zero_leakage() -> None:
    dates = pd.date_range("2026-01-01", periods=10, freq="D").strftime("%Y-%m-%d")
    df = pd.DataFrame(
        {
            "participant_id": ["001"] * 10,
            "origin_date": dates,
            "f1": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            "f2": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        }
    )
    fit_mask = np.array([True] * 6 + [False] * 4)
    seq_base, _ = build_causal_sequences(df, ["f1", "f2"], lookback_days=5, fit_mask=fit_mask)
    assert seq_base.shape == (10, 5, 4)

    # Check missingness mask on day index 2 (f1 is NaN -> mask channel 2 must be 0.0, f2 observed -> channel 3 must be 1.0)
    assert seq_base[2, -1, 2] == 0.0
    assert seq_base[2, -1, 3] == 1.0

    # Zero-leakage check: perturb days 6..9 (future test days) -> days 0..5 sequences must be identical
    df_pert = df.copy()
    df_pert.loc[6:, "f1"] = 999.0
    seq_pert, _ = build_causal_sequences(df_pert, ["f1", "f2"], lookback_days=5, fit_mask=fit_mask)
    assert np.allclose(seq_base[:6], seq_pert[:6])


def test_lstm_and_transformer_deterministic_reproducibility() -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(11)
    seq_all = rng.normal(0, 1, size=(40, 7, 6)).astype(np.float32)
    y_all = rng.uniform(1.0, 8.0, size=(40,)).astype(float)
    tr_mask = np.array([True] * 24 + [False] * 16)
    va_mask = np.array([False] * 24 + [True] * 8 + [False] * 8)

    cfg = SequenceModelConfig(lookback_days=7, hidden_dim=16, max_epochs=5, patience=3, seed=42)

    p_lstm_1, _ = train_and_predict_sequence_model("lstm", seq_all, y_all, tr_mask, va_mask, cfg)
    p_lstm_2, _ = train_and_predict_sequence_model("lstm", seq_all, y_all, tr_mask, va_mask, cfg)
    assert np.allclose(p_lstm_1, p_lstm_2, atol=1e-6)

    p_tr_1, _ = train_and_predict_sequence_model("transformer", seq_all, y_all, tr_mask, va_mask, cfg)
    p_tr_2, _ = train_and_predict_sequence_model("transformer", seq_all, y_all, tr_mask, va_mask, cfg)
    assert np.allclose(p_tr_1, p_tr_2, atol=1e-6)


def test_phase11_sequence_benchmark_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    df = _make_mini_panel(n_participants=6, n_days=35)
    cfg = SequenceModelConfig(lookback_days=7, hidden_dim=16, max_epochs=6, patience=3, seed=7)

    res = run_phase11_sequence_benchmark(df, output_dir=tmp_path, seq_config=cfg)
    models = set(res["metrics"]["model"])
    assert "Population_Ridge (Tabular)" in models
    assert "Compact_LSTM (L=7d)" in models
    assert "Compact_Transformer (L=7d)" in models
    assert "LSTM + Hybrid_Geometric_Gate_v2" in models
    assert "Transformer + Hybrid_Geometric_Gate_v2" in models
    assert (tmp_path / "phase11_sequence_comparison.png").exists()