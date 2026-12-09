"""
Phase 19: Tableau-Grade 100% Offline Interactive Dashboard Generator (Plotly).
Reads real PhenoCast run artifacts from any output folder (metrics, cold-start/break-even,
Exact SHAP, SDT FP/FN, and per-student predictions) and builds a single self-contained
offline HTML dashboard with interactive hover, zoom, and student-level filtering.
Zero data leaves the local machine; zero external CDN requests when Plotly is installed.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _find_first(base_dir: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        direct = base_dir / name
        if direct.exists():
            return direct
    for name in names:
        hits = sorted(base_dir.rglob(name), key=lambda p: p.stat().st_mtime, reverse=True)
        if hits:
            return hits[0]
    return None


def _safe_read_csv(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()


def _clean_model_label(name: str) -> str:
    return str(name).replace("_v2", "").replace("_", " ")


def build_interactive_dashboard(
    run_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    title: str = "PhenoCast — Interactive Research Dashboard",
) -> Path:
    """
    Generate a single self-contained offline interactive HTML dashboard from a PhenoCast run folder.
    Uses Plotly (`include_plotlyjs=True`) for full offline zoom/hover/export when available,
    with a lightweight interactive HTML fallback if Plotly is not installed.
    """
    base = Path(run_dir)
    if not base.exists():
        raise FileNotFoundError(f"Run directory does not exist: {base}")

    out_file = Path(output_path) if output_path is not None else (base / "PhenoCast_Interactive_Dashboard.html")

    # Discover real run artifacts
    metrics_df = _safe_read_csv(
        _find_first(base, ("test_metrics.csv", "phase11_sequence_metrics.csv", "cold_start_overall_ci.csv", "ablation_summary.csv"))
    )
    be_df = _safe_read_csv(_find_first(base, ("personalization_break_even.csv",)))
    cs_df = _safe_read_csv(_find_first(base, ("cold_start_curve_metrics.csv",)))
    shap_df = _safe_read_csv(_find_first(base, ("global_feature_importance.csv", "feature_importance.csv")))
    sdt_df = _safe_read_csv(_find_first(base, ("sdt_fp_fn_summary.csv",)))
    pred_df = _safe_read_csv(_find_first(base, ("test_predictions.csv", "predictions.csv", "cold_start_unseen_predictions.csv")))

    # Compute KPI cards strictly from available data
    best_model = "—"
    best_mae = "—"
    n_students = "—"
    highlight_metric = "—"

    if len(metrics_df) > 0:
        m_col = next((c for c in ("model", "model_id", "Model") if c in metrics_df.columns), None)
        mae_col = next((c for c in ("participant_macro_mae", "macro_mae", "overall_mae", "MAE") if c in metrics_df.columns), None)
        if m_col and mae_col:
            tmp = metrics_df[[m_col, mae_col]].dropna().sort_values(mae_col)
            if len(tmp) > 0:
                best_model = _clean_model_label(tmp.iloc[0][m_col])
                best_mae = f"{float(tmp.iloc[0][mae_col]):.4f}"
        if "n_participants" in metrics_df.columns:
            vals = metrics_df["n_participants"].dropna()
            if len(vals) > 0:
                n_students = str(int(vals.max()))

    if n_students == "—" and len(pred_df) > 0 and "participant_id" in pred_df.columns:
        n_students = str(int(pred_df["participant_id"].nunique()))

    if len(sdt_df) > 0 and "roc_auc" in sdt_df.columns:
        highlight_metric = f"Best AUC: {float(sdt_df['roc_auc'].max()):.3f}"
    elif len(be_df) > 0 and "break_even_bin" in be_df.columns:
        non_empty = [str(x) for x in be_df["break_even_bin"].dropna() if str(x).strip()]
        if non_empty:
            highlight_metric = f"Break-Even: {non_empty[0]}"

    # Try Plotly (100% offline embedded JS)
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
        has_plotly = True
    except Exception:
        has_plotly = False

    sections_html: list[str] = []
    plotly_js_embedded = False

    def _add_fig(fig: Any, sec_title: str, subtitle: str) -> None:
        nonlocal plotly_js_embedded
        include_js: Any = True if not plotly_js_embedded else False
        plotly_js_embedded = True
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#1E293B",
            plot_bgcolor="#0F172A",
            font=dict(family="Segoe UI, Tahoma, sans-serif", color="#F8FAFC", size=12),
            margin=dict(l=55, r=25, t=42, b=50),
            hovermode="closest",
        )
        div = pio.to_html(fig, full_html=False, include_plotlyjs=include_js, config={"displaylogo": False, "responsive": True})
        sections_html.append(
            f'<div class="card"><h2>{html.escape(sec_title)}</h2>'
            f'<p class="sub">{html.escape(subtitle)}</p>{div}</div>'
        )

    # Panel 1: Model Benchmark Comparison
    if has_plotly and len(metrics_df) > 0:
        m_col = next((c for c in ("model", "model_id", "Model") if c in metrics_df.columns), None)
        mae_col = next((c for c in ("participant_macro_mae", "macro_mae", "overall_mae", "MAE") if c in metrics_df.columns), None)
        if m_col and mae_col:
            df_m = metrics_df[[m_col, mae_col]].dropna().sort_values(mae_col)
            labels = [_clean_model_label(x) for x in df_m[m_col]]
            vals = df_m[mae_col].astype(float).tolist()
            colors = ["#10B981" if i == 0 else "#38BDF8" for i in range(len(vals))]
            fig = go.Figure(
                go.Bar(
                    x=vals,
                    y=labels,
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:.4f}" for v in vals],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>MAE: %{x:.4f}<extra></extra>",
                )
            )
            fig.update_layout(height=max(320, 42 * len(labels)), xaxis_title="Error (MAE — Lower is Better)", yaxis=dict(autorange="reversed"))
            _add_fig(fig, "1. Model Performance Benchmark", "Interactive comparison of candidate models (hover for exact values; click camera icon to export PNG).")

    # Panel 2: Personalization Break-Even / Cold-Start Curve
    if has_plotly and len(be_df) > 0 and {"model", "cold_start_bin", "delta_mae_mean"}.issubset(be_df.columns):
        fig = go.Figure()
        fig.add_hline(y=0.0, line_dash="dash", line_color="#94A3B8", annotation_text="Population Baseline (ΔMAE = 0)")
        palette = ["#38BDF8", "#10B981", "#A78BFA", "#F59E0B", "#F87171"]
        for i, m_name in enumerate(be_df["model"].unique()):
            sub = be_df[be_df["model"] == m_name]
            fig.add_trace(
                go.Scatter(
                    x=sub["cold_start_bin"].astype(str),
                    y=sub["delta_mae_mean"].astype(float),
                    mode="lines+markers",
                    name=_clean_model_label(m_name),
                    line=dict(width=2.6, color=palette[i % len(palette)]),
                    marker=dict(size=8),
                    hovertemplate="<b>%{fullData.name}</b><br>Tenure: %{x}<br>ΔMAE: %{y:.4f}<extra></extra>",
                )
            )
        fig.update_layout(height=380, xaxis_title="Unseen Student Observation Tenure", yaxis_title="ΔMAE (Personalized − Population)")
        _add_fig(fig, "2. Personalization Break-Even Curve", "Negative values indicate personalization outperforms the population baseline.")
    elif has_plotly and len(cs_df) > 0 and {"model", "cold_start_bin", "participant_macro_mae"}.issubset(cs_df.columns):
        fig = go.Figure()
        for m_name in cs_df["model"].unique():
            sub = cs_df[cs_df["model"] == m_name]
            fig.add_trace(
                go.Scatter(
                    x=sub["cold_start_bin"].astype(str),
                    y=sub["participant_macro_mae"].astype(float),
                    mode="lines+markers",
                    name=_clean_model_label(m_name),
                )
            )
        fig.update_layout(height=380, xaxis_title="Unseen Student Tenure", yaxis_title="Participant-Macro MAE")
        _add_fig(fig, "2. Cold-Start Online Learning Curve", "Error trajectory across student observation tenure.")

    # Panel 3: Exact SHAP Top Biomarkers
    if has_plotly and len(shap_df) > 0:
        f_col = next((c for c in ("feature", "feature_name", "Feature") if c in shap_df.columns), None)
        v_col = next((c for c in ("mean_abs_shap", "importance", "Mean_Abs_SHAP") if c in shap_df.columns), None)
        if f_col and v_col:
            top_s = shap_df[[f_col, v_col]].dropna().sort_values(v_col, ascending=False).head(12)
            fig = go.Figure(
                go.Bar(
                    x=top_s[v_col].astype(float).tolist(),
                    y=top_s[f_col].astype(str).tolist(),
                    orientation="h",
                    marker_color="#F59E0B",
                    text=[f"{float(v):.4f}" for v in top_s[v_col]],
                    textposition="outside",
                )
            )
            fig.update_layout(height=380, xaxis_title="Mean |SHAP Value|", yaxis=dict(autorange="reversed"))
            _add_fig(fig, "3. Exact SHAP Top Behavioral Biomarkers", "Global feature attribution magnitudes across test observations.")

    # Panel 4: SDT FP/FN Reduction
    if has_plotly and len(sdt_df) > 0 and {"model", "fp", "fn"}.issubset(sdt_df.columns):
        fig = go.Figure()
        labels = [_clean_model_label(m) for m in sdt_df["model"]]
        fig.add_trace(go.Bar(name="False Positives (FP)", x=labels, y=sdt_df["fp"].astype(int), marker_color="#F59E0B"))
        fig.add_trace(go.Bar(name="False Negatives (FN)", x=labels, y=sdt_df["fn"].astype(int), marker_color="#EF4444"))
        fig.update_layout(barmode="group", height=370, yaxis_title="Error Count (Lower is Better)")
        _add_fig(fig, "4. Signal Detection Theory (SDT) — FP & FN Comparison", "Clinical early-warning error counts across models.")

    # Panel 5: Interactive Student Trajectory Explorer (Tableau-style Student Filter)
    student_explorer_html = ""
    if len(pred_df) > 0 and "participant_id" in pred_df.columns:
        y_col = next((c for c in ("y_true", "observed_target", "stress") if c in pred_df.columns), None)
        d_col = next((c for c in ("date", "target_date", "origin_date") if c in pred_df.columns), None)
        ignore = {"participant_id", "date", "target_date", "origin_date", "y_true", "observed_target", "stress", "prior_stress_days", "cold_start_bin"}
        pred_cols = [c for c in pred_df.columns if c not in ignore and not str(c).startswith("alpha__") and pd.api.types.is_numeric_dtype(pred_df[c])][:4]
        if y_col and pred_cols:
            pids = sorted(pred_df["participant_id"].astype(str).unique().tolist())[:40]
            payload: dict[str, dict[str, Any]] = {}
            for pid in pids:
                sub = pred_df[pred_df["participant_id"].astype(str) == pid]
                x_vals = sub[d_col].astype(str).tolist() if d_col else list(range(1, len(sub) + 1))
                entry: dict[str, Any] = {
                    "x": x_vals,
                    "y_true": [None if pd.isna(v) else round(float(v), 3) for v in sub[y_col]],
                    "models": {},
                }
                for mc in pred_cols:
                    entry["models"][_clean_model_label(mc)] = [None if pd.isna(v) else round(float(v), 3) for v in sub[mc]]
                payload[pid] = entry

            opts = "".join(f'<option value="{html.escape(p)}">Student {html.escape(p)}</option>' for p in pids)
            student_explorer_html = f"""
            <div class="card">
              <div class="card-head">
                <div>
                  <h2>5. Idiographic Student Trajectory Explorer</h2>
                  <p class="sub">Tableau-style participant filter: select any student to inspect observed vs. predicted stress trajectories.</p>
                </div>
                <select id="studentSelect" class="picker" onchange="renderStudent(this.value)">{opts}</select>
              </div>
              <div id="studentChart" style="width:100%;height:380px;"></div>
            </div>
            <script>
            const STUDENT_DATA = {json.dumps(payload, ensure_ascii=False)};
            function renderStudent(pid) {{
              const d = STUDENT_DATA[pid];
              if (!d) return;
              if (typeof Plotly !== "undefined") {{
                const traces = [{{
                  x: d.x, y: d.y_true, mode: "lines+markers", name: "Observed Stress",
                  line: {{color: "#F8FAFC", width: 3}}, marker: {{size: 6}}
                }}];
                const cols = ["#38BDF8", "#10B981", "#A78BFA", "#F59E0B"];
                let i = 0;
                for (const [mName, vals] of Object.entries(d.models)) {{
                  traces.push({{
                    x: d.x, y: vals, mode: "lines", name: mName,
                    line: {{color: cols[i % cols.length], width: 2, dash: i === 0 ? "dot" : "solid"}}
                  }});
                  i++;
                }}
                Plotly.newPlot("studentChart", traces, {{
                  template: "plotly_dark", paper_bgcolor: "#1E293B", plot_bgcolor: "#0F172A",
                  font: {{color: "#F8FAFC", family: "Segoe UI, sans-serif"}},
                  margin: {{l: 50, r: 20, t: 30, b: 45}},
                  xaxis: {{title: "Day / Date"}}, yaxis: {{title: "Stress Level"}},
                  legend: {{orientation: "h", y: 1.12}}
                }}, {{displaylogo: false, responsive: true}});
              }} else {{
                document.getElementById("studentChart").innerHTML =
                  "<p style='padding:20px;color:#CBD5E1;'>Student " + pid + " (" + d.x.length + " days loaded). Install plotly (`pip install plotly`) for interactive charts.</p>";
              }}
            }}
            if (Object.keys(STUDENT_DATA).length > 0) {{
              renderStudent(Object.keys(STUDENT_DATA)[0]);
            }}
            </script>
            """

    if not sections_html and not student_explorer_html:
        sections_html.append(
            '<div class="card"><h2>No Plot Artifacts Found Yet</h2>'
            '<p class="sub">Run an analysis in Tabs 1–5 first so CSV results are available in this output folder.</p></div>'
        )

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  body {{ margin: 0; font-family: 'Segoe UI', Inter, Tahoma, sans-serif; background: #0F172A; color: #F8FAFC; }}
  header {{ background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%); padding: 22px 32px; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
  header h1 {{ margin: 0; font-size: 22px; color: #F8FAFC; }}
  header .meta {{ color: #94A3B8; font-size: 13px; }}
  .badge {{ background: #064E3B; color: #A7F3D0; border: 1px solid #10B981; border-radius: 999px; padding: 5px 12px; font-size: 12px; font-weight: 600; }}
  main {{ max-width: 1280px; margin: 22px auto; padding: 0 20px 40px 20px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ background: #1E293B; border: 1px solid #334155; border-radius: 10px; padding: 16px 18px; }}
  .kpi .lbl {{ color: #94A3B8; font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi .val {{ color: #38BDF8; font-size: 22px; font-weight: 700; margin-top: 6px; word-break: break-word; }}
  .card {{ background: #1E293B; border: 1px solid #334155; border-radius: 12px; padding: 18px 20px; margin-bottom: 18px; }}
  .card h2 {{ margin: 0 0 4px 0; font-size: 17px; color: #E2E8F0; }}
  .card .sub {{ margin: 0 0 12px 0; font-size: 13px; color: #94A3B8; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 10px; }}
  .picker {{ background: #0F172A; color: #F8FAFC; border: 1px solid #38BDF8; border-radius: 6px; padding: 7px 12px; font-size: 13px; font-weight: 600; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{html.escape(title)}</h1>
    <div class="meta">Source Folder: {html.escape(str(base.name))} &nbsp;|&nbsp; Digital Phenotyping &amp; Psychological Forecasting</div>
  </div>
  <span class="badge">100% Offline • Local Privacy Preserved</span>
</header>
<main>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Best Model</div><div class="val">{html.escape(best_model)}</div></div>
    <div class="kpi"><div class="lbl">Best Macro MAE</div><div class="val">{html.escape(best_mae)}</div></div>
    <div class="kpi"><div class="lbl">Participants Evaluated</div><div class="val">{html.escape(n_students)}</div></div>
    <div class="kpi"><div class="lbl">Clinical / Break-Even Highlight</div><div class="val">{html.escape(highlight_metric)}</div></div>
  </div>
  {''.join(sections_html)}
  {student_explorer_html}
</main>
</body>
</html>
"""
    out_file.write_text(page_html, encoding="utf-8")
    return out_file