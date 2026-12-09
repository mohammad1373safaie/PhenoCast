from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from phenostress.contracts.models import ColumnMapping, HybridConfig, StudyConfig
from phenostress.data.importer import import_dataset
from phenostress.features.builder import build_features
from phenostress.modeling.baselines import fit_population_ridge
from phenostress.analysis.statistical_inference import run_statistical_inference_suite
from phenostress.modeling.geometric_gate_benchmark import (
    WeightedGeometricGateConfig,
    _assign_chronological_splits,
    _evaluate_predictions,
    compute_causal_quality_index,
    compute_causal_relative_reliability,
    compute_history_sufficiency,
    compute_weighted_geometric_gate,
    slice_protocol_window,
)
from phenostress.modeling.hybrid import compute_personal_residual_history

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    nn = None  # type: ignore
    DataLoader = None  # type: ignore
    TensorDataset = None  # type: ignore
    _HAS_TORCH = False

SequenceArch = Literal["lstm", "transformer"]


@dataclass(frozen=True)
class SequenceModelConfig:
    """Compact, regularized PyTorch sequence model configuration (CPU-friendly & deterministic)."""

    lookback_days: int = 7
    hidden_dim: int = 32
    num_layers: int = 1
    n_heads: int = 4
    dropout: float = 0.20
    learning_rate: float = 3e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 45
    patience: int = 7
    seed: int = 7


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "کتابخانهٔ PyTorch نصب نیست. برای اجرای مدل‌های دنباله‌ای (LSTM و Transformer) دستور زیر را اجرا کنید:\n"
            "  .venv\\Scripts\\python.exe -m pip install torch"
        )


def _set_deterministic_seed(seed: int) -> None:
    _require_torch()
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def build_causal_sequences(
    df: pd.DataFrame,
    feature_columns: list[str],
    lookback_days: int = 7,
    fit_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Build strictly causal 3D missingness-aware sequence tensors of shape (N, L, 2 * F):
      - Channels [0 : F]:   z-standardized features (mean/std fitted STRICTLY on fit_mask), NaNs -> 0.0
      - Channels [F : 2*F]: binary observation mask (1.0 if observed, 0.0 if missing/padded)

    Zero-leakage guarantee:
      For row (participant i, origin_date t), the lookback window uses ONLY calendar days
      in [t - L + 1, ..., t] belonging to the same participant i.
    """
    n_rows = len(df)
    n_feats = len(feature_columns)
    L = int(lookback_days)

    raw_X = df[feature_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    # Fit scaler strictly on training rows (fit_mask) to prevent any test-set leakage
    if fit_mask is None:
        fit_mask = np.ones(n_rows, dtype=bool)
    train_X = raw_X[fit_mask]
    means = np.nanmean(train_X, axis=0)
    stds = np.nanstd(train_X, axis=0)
    means = np.where(np.isfinite(means), means, 0.0)
    stds = np.where(np.isfinite(stds) & (stds > 1e-8), stds, 1.0)

    obs_mask = np.isfinite(raw_X).astype(np.float32)
    norm_X = np.where(np.isfinite(raw_X), (raw_X - means) / stds, 0.0).astype(np.float32)
    # Clip extreme standardized outliers for numerical stability in neural networks
    norm_X = np.clip(norm_X, -8.0, 8.0)

    origin_ns = pd.to_datetime(df["origin_date"], format="%Y-%m-%d").to_numpy(dtype="datetime64[D]")
    seq_tensor = np.zeros((n_rows, L, 2 * n_feats), dtype=np.float32)

    for _, idx_arr in df.groupby("participant_id", sort=False).indices.items():
        order = np.argsort(origin_ns[idx_arr], kind="mergesort")
        p_idx = idx_arr[order]
        p_dates = origin_ns[p_idx]
        p_norm = norm_X[p_idx]
        p_mask = obs_mask[p_idx]

        # Vectorized exact calendar-day lookback (respects missing days, ~100x faster on 260k+ rows)
        p_days = p_dates.astype(np.int64)
        n_p = len(p_days)
        local_pos = np.arange(n_p)
        for offset in range(L):
            # step 0 = t - (L - 1), ..., step L-1 = t
            lag = (L - 1) - offset
            target_days = p_days - lag
            found = np.searchsorted(p_days, target_days, side="left")
            safe_found = np.minimum(found, n_p - 1)
            matched = (found < n_p) & (p_days[safe_found] == target_days) & (safe_found <= local_pos)
            if np.any(matched):
                dst = p_idx[matched]
                src = safe_found[matched]
                seq_tensor[dst, offset, :n_feats] = p_norm[src]
                seq_tensor[dst, offset, n_feats:] = p_mask[src]

    scaler_stats = {"means": means, "stds": stds}
    return seq_tensor, scaler_stats


if _HAS_TORCH:

    class CompactStressLSTM(nn.Module):
        """Lightweight regularized LSTM for daily academic stress forecasting."""

        def __init__(self, input_dim: int, hidden_dim: int = 32, num_layers: int = 1, dropout: float = 0.2) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden_dim, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            last_h = self.norm(out[:, -1, :])
            return self.head(self.drop(last_h)).squeeze(-1)

    class CompactStressTransformer(nn.Module):
        """Compact Temporal Transformer Encoder with learnable positional embeddings."""

        def __init__(
            self,
            input_dim: int,
            seq_len: int,
            d_model: int = 32,
            n_heads: int = 4,
            num_layers: int = 1,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            self.in_proj = nn.Linear(input_dim, d_model)
            self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
            nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(d_model)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(d_model, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x) + self.pos_emb[:, : x.size(1), :]
            enc = self.encoder(h)
            # Combine last-day token with temporal mean pooling for stability
            pooled = 0.5 * enc[:, -1, :] + 0.5 * enc.mean(dim=1)
            return self.head(self.drop(self.norm(pooled))).squeeze(-1)


def train_and_predict_sequence_model(
    arch: SequenceArch,
    seq_all: np.ndarray,
    y_all: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    cfg: SequenceModelConfig,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """
    Train CompactStressLSTM or CompactStressTransformer strictly on train_mask,
    apply early stopping strictly on val_mask (L1Loss / MAE), and return
    predictions for all rows + epoch loss history.
    """
    _require_torch()
    _set_deterministic_seed(cfg.seed)
    device = torch.device("cpu")

    X_tr = torch.tensor(seq_all[train_mask], dtype=torch.float32, device=device)
    y_tr = torch.tensor(y_all[train_mask], dtype=torch.float32, device=device)
    X_va = torch.tensor(seq_all[val_mask], dtype=torch.float32, device=device)
    y_va = torch.tensor(y_all[val_mask], dtype=torch.float32, device=device)

    input_dim = seq_all.shape[2]
    seq_len = seq_all.shape[1]

    if arch == "lstm":
        model: nn.Module = CompactStressLSTM(
            input_dim=input_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
        ).to(device)
    elif arch == "transformer":
        model = CompactStressTransformer(
            input_dim=input_dim,
            seq_len=seq_len,
            d_model=cfg.hidden_dim,
            n_heads=cfg.n_heads,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
        ).to(device)
    else:
        raise ValueError(f"Unsupported sequence architecture: {arch}")

    # Initialize output bias to training target mean for faster convergence
    with torch.no_grad():
        if hasattr(model, "head") and isinstance(model.head, nn.Linear):
            model.head.bias.fill_(float(y_tr.mean().item()))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    criterion = nn.L1Loss()

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    loader = DataLoader(
        TensorDataset(X_tr, y_tr),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=gen,
    )

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    wait = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        tr_losses = []
        for bx, by in loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            va_pred = model(X_va)
            va_loss = float(criterion(va_pred, y_va).item())

        tr_mean = float(np.mean(tr_losses)) if tr_losses else float("nan")
        history.append({"epoch": float(epoch), "train_mae": tr_mean, "val_mae": va_loss})

        if va_loss < best_val_loss - 1e-5:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    preds_all = np.empty(len(seq_all), dtype=float)
    chunk_size = 4096
    with torch.no_grad():
        for start in range(0, len(seq_all), chunk_size):
            end = min(start + chunk_size, len(seq_all))
            xb = torch.from_numpy(seq_all[start:end]).to(dtype=torch.float32, device=device)
            preds_all[start:end] = model(xb).detach().cpu().numpy().astype(float)

    return preds_all, history


def run_phase11_sequence_benchmark(
    daily_df: pd.DataFrame,
    output_dir: str | Path,
    seq_config: SequenceModelConfig | None = None,
    window_days: int | None = None,
    ridge_alpha: float = 10.0,
) -> dict[str, pd.DataFrame]:
    """
    Fair apples-to-apples comparison on identical strict chronological splits:
      1) Population_Ridge (Tabular Linear)
      2) Compact_LSTM (PyTorch Sequence)
      3) Compact_Transformer (PyTorch Temporal Attention)
      4) LSTM + Hybrid_Geometric_Gate_v2 (Personalized Deep Sequence)
      5) Transformer + Hybrid_Geometric_Gate_v2 (Personalized Deep Sequence)
    """
    _require_torch()
    cfg = seq_config or SequenceModelConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sliced = slice_protocol_window(daily_df, window_days=window_days)
    scfg = StudyConfig(study_id="phase11_sequence_benchmark", data_mode="real", seed=cfg.seed)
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
        raise RuntimeError(f"خطا در ورود داده: {imp.errors}")

    fset = build_features(imp.dataset)
    if fset.table is None:
        raise RuntimeError(f"خطا در ساخت ویژگی‌ها: {fset.errors}")

    df = _assign_chronological_splits(fset.table)
    feats = [c for c in fset.feature_columns if c != "feature_coverage"]

    train_mask = ((df["split"] == "train") & df["observed_target"].notna()).to_numpy()
    val_mask = ((df["split"] == "val") & df["observed_target"].notna()).to_numpy()
    test_mask = ((df["split"] == "test") & df["observed_target"].notna()).to_numpy()

    train_df = df.loc[train_mask]
    test_df = df.loc[test_mask]
    y_all = df["observed_target"].to_numpy(dtype=float)

    # 1) Tabular baseline: Population Ridge
    ridge_model = fit_population_ridge(train_df, feats, ridge_alpha=ridge_alpha)
    ridge_test_preds = ridge_model.predict(test_df[feats].to_numpy(dtype=float))

    # 2) Build strictly causal missingness-aware sequences (scaler fitted ONLY on train_mask)
    seq_all, _ = build_causal_sequences(
        df, feature_columns=feats, lookback_days=cfg.lookback_days, fit_mask=train_mask
    )

    # 3) Train Compact LSTM & Compact Transformer
    lstm_all, lstm_hist = train_and_predict_sequence_model(
        "lstm", seq_all, y_all, train_mask, val_mask, cfg
    )
    trans_all, trans_hist = train_and_predict_sequence_model(
        "transformer", seq_all, y_all, train_mask, val_mask, cfg
    )

    # 4) Combine Deep Sequence Models with Weighted Geometric Hybrid Gate v2
    gate_cfg = WeightedGeometricGateConfig()
    hcfg = HybridConfig(min_personal_errors=gate_cfg.min_personal_errors)
    q_all = compute_causal_quality_index(df, window_days=gate_cfg.quality_window_days)
    h_all = compute_history_sufficiency(
        df["feature_history_days"].to_numpy(dtype=float), tau_days=gate_cfg.tau_days
    )

    def _apply_hybrid_gate_on_backbone(backbone_preds_all: np.ndarray) -> np.ndarray:
        # Use strictly val+test causal residuals (masking train residuals so in-sample train error is never used)
        oos_backbone = backbone_preds_all.copy()
        oos_backbone[train_mask] = np.nan
        delta, _ = compute_personal_residual_history(df, oos_backbone, hcfg)
        r_eff = compute_causal_relative_reliability(
            df,
            oos_backbone,
            delta,
            ewma_lambda=gate_cfg.ewma_lambda,
            min_personal_errors=gate_cfg.min_personal_errors,
            eps=gate_cfg.eps,
        )
        alpha = compute_weighted_geometric_gate(h_all, r_eff, q_all, gate_cfg)
        return (backbone_preds_all + alpha * delta)[test_mask]

    lstm_hybrid_test = _apply_hybrid_gate_on_backbone(lstm_all)
    trans_hybrid_test = _apply_hybrid_gate_on_backbone(trans_all)

    model_outputs = {
        "Population_Ridge (Tabular)": ridge_test_preds,
        f"Compact_LSTM (L={cfg.lookback_days}d)": lstm_all[test_mask],
        f"Compact_Transformer (L={cfg.lookback_days}d)": trans_all[test_mask],
        "LSTM + Hybrid_Geometric_Gate_v2": lstm_hybrid_test,
        "Transformer + Hybrid_Geometric_Gate_v2": trans_hybrid_test,
    }

    rows = []
    for name, preds in model_outputs.items():
        m = _evaluate_predictions(test_df, preds)
        rows.append({"model": name, **m})

    metrics_df = pd.DataFrame(rows).sort_values("participant_macro_mae", ignore_index=True)
    metrics_df.to_csv(out_dir / "sequence_benchmark_metrics.csv", index=False, encoding="utf-8-sig")

    # Phase 12: Export row-level test predictions & run Cluster Bootstrap 95% CI + Wilcoxon (Holm-Bonferroni)
    meta_cols = [c for c in ("participant_id", "origin_date", "target_date", "date", "observed_target") if c in test_df.columns]
    pred_table = test_df[meta_cols].copy()
    for name, preds in model_outputs.items():
        pred_table[name] = np.asarray(preds, dtype=float)
    pred_table.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    stats_res = run_statistical_inference_suite(
        pred_table,
        list(model_outputs.keys()),
        output_dir=out_dir,
        n_boot=2000,
        seed=cfg.seed,
    )

    hist_df = pd.concat(
        [
            pd.DataFrame(lstm_hist).assign(arch="lstm"),
            pd.DataFrame(trans_hist).assign(arch="transformer"),
        ],
        ignore_index=True,
    )
    hist_df.to_csv(out_dir / "sequence_training_history.csv", index=False, encoding="utf-8-sig")

    # 300-DPI Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=300)
    plot_df = metrics_df.sort_values("participant_macro_mae", ascending=False)
    colors = [
        "#0f766e" if "Hybrid" in m else ("#7c3aed" if ("LSTM" in m or "Transformer" in m) else "#64748b")
        for m in plot_df["model"]
    ]
    ax.barh(plot_df["model"], plot_df["participant_macro_mae"], color=colors, alpha=0.9)
    ax.set_xlabel("Test Participant-Macro MAE (Lower is Better)")
    suffix = f" ({window_days}-Day Window)" if window_days else " (Full Timeline)"
    ax.set_title(f"Phase 11: Deep Sequence Models (LSTM & Transformer) vs. Tabular{suffix}")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "phase11_sequence_comparison.png", dpi=300)
    plt.close(fig)

    return {
        "metrics": metrics_df,
        "history": hist_df,
        "cluster_bootstrap_ci": stats_res["cluster_bootstrap_ci"],
        "wilcoxon_vs_best_holm": stats_res["wilcoxon_vs_best_holm"],
        "pairwise_wilcoxon_holm": stats_res["pairwise_wilcoxon_holm"],
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 11 PyTorch LSTM & Compact Temporal Transformer benchmark."
    )
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lookback-days", type=int, default=7)
    parser.add_argument("--window-days", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=45)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    df = pd.read_csv(
        args.input_csv,
        dtype={"participant_id": "string", "date": "string"},
        encoding="utf-8-sig",
    )
    cfg = SequenceModelConfig(
        lookback_days=args.lookback_days,
        max_epochs=args.max_epochs,
        seed=args.seed,
    )
    win_days = args.window_days if (args.window_days is not None and args.window_days > 0) else None
    horizon_label = f"{win_days}-Day Window" if win_days else "Full Multi-Year Horizon"
    print(f"[PhenoStress] Running Phase 11 + Phase 12 ({horizon_label}, rows={len(df):,}, max_epochs={cfg.max_epochs})...", flush=True)
    res = run_phase11_sequence_benchmark(
        df,
        output_dir=args.output_dir,
        seq_config=cfg,
        window_days=win_days,
    )
    print(f"\n=== Phase 11: Deep Sequence Models Benchmark ({horizon_label}) ===")
    print(
        res["metrics"][
            ["model", "n_test_rows", "participant_macro_mae", "overall_mae", "overall_rmse"]
        ].to_string(index=False)
    )
    print("\n=== Phase 12: Participant-Level Cluster Bootstrap 95% CI ===")
    print(
        res["cluster_bootstrap_ci"][
            ["model", "n_participants", "participant_macro_mae", "macro_mae_ci_low", "macro_mae_ci_high", "overall_rmse"]
        ].to_string(index=False)
    )
    print("\n=== Phase 12: Paired Wilcoxon Signed-Rank vs. Best Model (Holm-Bonferroni) ===")
    print(
        res["wilcoxon_vs_best_holm"][
            ["model_a", "model_b", "n_paired_participants", "mean_diff_mae", "pct_participants_a_better", "p_raw", "p_holm", "significant_holm_05", "rank_biserial_r"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    _cli()