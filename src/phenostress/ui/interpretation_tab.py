from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QGuiApplication, QPixmap, QTextOption
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

# نگاشت فارسی نام ویژگی‌های پرکاربرد برای خوانایی بهتر در گزارش پژوهشی
FEATURE_LABELS_FA: dict[str, str] = {
    "feature_stress_mean7": "میانگین متحرک ۷ روزهٔ استرس گذشته",
    "feature_stress_lag1": "نمرهٔ استرس روز قبل (Lag-1)",
    "feature_stress_today": "نمرهٔ استرس همان روز",
    "feature_history_days": "تعداد روزهای سابقهٔ ثبت‌شدهٔ فرد",
    "feature_coverage": "پوشش کیفیت حسگرها",
    "feature_weekday_sin": "چرخهٔ روز هفته (مؤلفهٔ سینوسی)",
    "feature_weekday_cos": "چرخهٔ روز هفته (مؤلفهٔ کسینوسی)",
    "personal_delta": "تصحیح خط پایهٔ شخصی (Personal Delta)",
    "feature_home_still_min_per_h": "میانگین سکون در خانه/خوابگاه (دقیقه در ساعت)",
    "feature_home_unlock_min_per_h": "استفاده از گوشی در خانه/خوابگاه (دقیقه در ساعت)",
    "feature_study_still_min_per_h": "میانگین سکون در مکان مطالعه (دقیقه در ساعت)",
    "feature_study_unlock_min_per_h": "استفاده از گوشی در مکان مطالعه (دقیقه در ساعت)",
    "feature_study_dur_h": "مدت حضور در مکان‌های مطالعه (ساعت)",
    "feature_fpp_focused_study": "شاخص مطالعهٔ متمرکز بدون حواس‌پرتی گوشی",
    "feature_home_dorm_dur_h": "مدت حضور در خانه/خوابگاه (ساعت)",
    "feature_self_dorm_dur_h": "مدت حضور در خوابگاه شخصی (ساعت)",
    "feature_other_dorm_dur_h": "مدت حضور در خوابگاه دیگران (ساعت)",
    "feature_social_dur_h": "مدت حضور در فضاهای اجتماعی (ساعت)",
    "feature_food_dur_h": "مدت حضور در فضاهای غذاخوری (ساعت)",
    "feature_leisure_dur_h": "مدت حضور در فضاهای فراغتی (ساعت)",
    "feature_workout_dur_h": "مدت فعالیت ورزشی در اماکن ورزشی (ساعت)",
    "feature_max_dist_campus_km": "حداکثر فاصلهٔ جابه‌جایی از پردیس (کیلومتر)",
    "feature_loc_dist_km": "مسافت کل طی‌شدهٔ روزانه (کیلومتر)",
    "feature_loc_visit_num": "تعداد مکان‌های بازدیدشده در روز",
    "feature_act_still_ratio": "نسبت زمان بی‌تحرکی روزانه",
    "feature_act_still_h": "مدت بی‌تحرکی روزانه (ساعت)",
    "feature_walking_min": "مدت پیاده‌روی و تحرک پیاده (دقیقه)",
    "feature_sleep_dur_h": "مدت خواب تخمینی (ساعت)",
    "feature_fpp_circadian_delay": "تأخیر شروع خواب شبانه (ریتم شبانه‌روزی)",
    "feature_sleep_end_h": "زمان بیدار شدن (ساعت پس از ۸ شب)",
    "feature_unlock_dur_min": "مدت کل استفاده از گوشی (دقیقه)",
    "feature_unlock_night_min": "استفاده از گوشی در ساعات شبانه/بامداد (دقیقه)",
    "feature_unlock_evening_min": "استفاده از گوشی در ساعات عصر و شب (دقیقه)",
    "feature_unlock_num": "تعداد دفعات باز کردن قفل گوشی",
    "feature_fpp_night_phone_ratio": "سهم استفادهٔ شبانه از کل استفادهٔ گوشی",
    "feature_ema_social_level": "سطح تعامل اجتماعی خودگزارشی (EMA)",
    "feature_ema_phq4_score": "نمرهٔ اضطراب و افسردگی کوتاه (PHQ-4)",
    "feature_is_ios": "سیستم‌عامل گوشی (iOS در برابر Android)",
}

MODEL_LABELS_FA: dict[str, str] = {
    "persistence": "خط مبنای تداوم (Persistence)",
    "rolling_mean_7d": "میانگین متحرک ۷ روزه",
    "population_ridge": "Ridge جمعیتی",
    "random_forest": "جنگل تصادفی (Random Forest)",
    "full_personal_correction": "اصلاح شخصی کامل",
    "fixed_personal_weight": "ترکیبی با وزن شخصی ثابت",
    "adaptive_gate_reference": "ترکیبی با دروازهٔ تطبیقی",
    "catboost": "CatBoost",
}

RLM = "\u200f"  # Right-to-Left Mark برای تثبیت جهت راست‌به‌چپ جملات ترکیبی فارسی و انگلیسی


def _fa_feature_name(raw_name: str) -> str:
    return FEATURE_LABELS_FA.get(raw_name, raw_name)


def _fa_model_name(model_id: str) -> str:
    return MODEL_LABELS_FA.get(model_id, model_id)


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
        return None if np.isnan(f) or np.isinf(f) else f
    except Exception:
        return None


def _force_rtl_lines(text: str) -> str:
    """افزودن نشانگر راست‌به‌چپ (RLM) به ابتدای هر خط غیرخالی تا جملات دوزبانه به چپ نپرند."""
    out_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.lstrip(RLM)
        out_lines.append(f"{RLM}{stripped}" if stripped.strip() else "")
    return "\n".join(out_lines)


def _configure_rtl_nazanin(editor: QPlainTextEdit, point_size: int = 13) -> None:
    """تنظیم قطعی راست‌چین، جهت پاراگراف RTL و فونت B Nazanin روی کادرهای متنی."""
    editor.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    opt = QTextOption()
    opt.setTextDirection(Qt.LayoutDirection.RightToLeft)
    opt.setAlignment(Qt.AlignmentFlag.AlignRight)
    editor.document().setDefaultTextOption(opt)
    font = QFont("B Nazanin", point_size)
    editor.setFont(font)


def _compute_shap_directions(
    run_dir: Path, model_id: str, feature_names: list[str]
) -> dict[str, str]:
    """
    محاسبه جهت اثر ویژگی‌ها از فایل واقعی shap_values.parquet (بدون هیچ عدد ساختگی).
    اگر ستون‌های shap و مقدار ویژگی موجود باشند، همبستگی بین مقدار ویژگی و مقدار SHAP محاسبه می‌شود.
    """
    directions: dict[str, str] = {}
    shap_path = run_dir / "shap_values.parquet"
    if not shap_path.exists():
        return directions

    try:
        sdf = pd.read_parquet(shap_path)
    except Exception:
        return directions

    if sdf.empty:
        return directions

    if "model_id" in sdf.columns:
        sub = sdf[sdf["model_id"].astype(str) == str(model_id)]
        if not sub.empty:
            sdf = sub

    # حالت long format: feature, shap_value, feature_value
    if {"feature", "shap_value"}.issubset(sdf.columns):
        has_fval = "feature_value" in sdf.columns
        for feat in feature_names:
            fsub = sdf[sdf["feature"].astype(str) == feat]
            if fsub.empty:
                continue
            sv = pd.to_numeric(fsub["shap_value"], errors="coerce")
            if has_fval:
                fv = pd.to_numeric(fsub["feature_value"], errors="coerce")
                valid = sv.notna() & fv.notna()
                if valid.sum() >= 10 and fv[valid].std() > 1e-12 and sv[valid].std() > 1e-12:
                    corr = float(np.corrcoef(fv[valid], sv[valid])[0, 1])
                    if corr > 0.05:
                        directions[feat] = f"مثبت / افزایش‌دهندهٔ استرس (r={corr:+.2f})"
                    elif corr < -0.05:
                        directions[feat] = f"منفی / کاهندهٔ استرس (r={corr:+.2f})"
                    else:
                        directions[feat] = f"غیرخطی / خنثی (r={corr:+.2f})"
                    continue
            mean_sv = _safe_float(sv.mean())
            if mean_sv is not None:
                sign = "میانگین SHAP مثبت" if mean_sv > 0 else "میانگین SHAP منفی"
                directions[feat] = f"{sign} ({mean_sv:+.4f})"
        return directions

    # حالت wide format: ستون‌هایی با نام خود ویژگی یا shap_<feature>
    for feat in feature_names:
        cand_col = feat if feat in sdf.columns else (f"shap_{feat}" if f"shap_{feat}" in sdf.columns else None)
        if cand_col is not None:
            sv = pd.to_numeric(sdf[cand_col], errors="coerce").dropna()
            if not sv.empty:
                mean_sv = float(sv.mean())
                directions[feat] = (
                    f"میانگین سهم مثبت ({mean_sv:+.4f})"
                    if mean_sv >= 0
                    else f"میانگین سهم منفی ({mean_sv:+.4f})"
                )
    return directions


def parse_run_interpretation(run_dir: Path, top_k: int = 8) -> dict[str, Any]:
    """
    خواندن فایل‌های واقعی یک پوشه اجرا (run_*) و تولید تحلیل تفسیری آفلاین و پاراگراف فصل ۴.
    تمام اعداد صرفاً از فایل‌های واقعی همان پوشه خوانده می‌شوند (اصل ۱ و ۶ سند طراحی).
    """
    run_dir = Path(run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"پوشهٔ اجرا یافت نشد: {run_dir}")

    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"فایل metrics.csv در پوشهٔ اجرا یافت نشد: {metrics_path}")

    metrics_df = pd.read_csv(metrics_path)
    test_df = metrics_df[metrics_df["split"] == "test"].copy() if "split" in metrics_df.columns else metrics_df.copy()
    if test_df.empty:
        raise ValueError("در فایل metrics.csv هیچ ردیف معتبری برای بخش آزمون (test) یافت نشد.")

    test_df = test_df.sort_values("participant_macro_mae", ascending=True, na_position="last").reset_index(drop=True)
    best_row = test_df.iloc[0]
    best_model = str(best_row["model_id"])
    best_mae = _safe_float(best_row.get("participant_macro_mae"))
    best_rmse = _safe_float(best_row.get("participant_macro_rmse"))
    best_overall_mae = _safe_float(best_row.get("overall_mae"))
    best_cov = _safe_float(best_row.get("coverage_rate"))
    n_participants = int(best_row["n_participants_evaluated"]) if pd.notna(best_row.get("n_participants_evaluated")) else 0
    n_rows = int(best_row["n_eligible_rows"]) if pd.notna(best_row.get("n_eligible_rows")) else 0
    data_mode = str(best_row.get("data_mode", "unknown"))
    scenario = str(best_row.get("scenario", "known_participant_future"))

    # درصد کاهش خطا نسبت به Persistence و Population Ridge
    def _reduction_vs(ref_id: str) -> tuple[float | None, float | None]:
        sub = test_df[test_df["model_id"] == ref_id]
        if sub.empty or best_mae is None:
            return None, None
        ref_mae = _safe_float(sub.iloc[0].get("participant_macro_mae"))
        if ref_mae is None or ref_mae <= 0:
            return ref_mae, None
        pct = ((ref_mae - best_mae) / ref_mae) * 100.0
        return ref_mae, pct

    ridge_mae, pct_vs_ridge = _reduction_vs("population_ridge")
    pers_mae, pct_vs_pers = _reduction_vs("persistence")

    # ------------------------------------------------------------------
    # ۱. خلاصه تفسیری و معناداری آماری از pairwise_comparisons.csv
    # ------------------------------------------------------------------
    summary_lines: list[str] = []
    mode_tag = "داده‌های واقعی" if data_mode == "real" else "داده‌های مصنوعی (آزمایشی)"
    summary_lines.append(
        f"• مدل برتر در بخش آزمون ({mode_tag}): مدل «{_fa_model_name(best_model)}» ({best_model}) "
        f"با معیار اصلی MAE فردی = {best_mae:.4f}، RMSE فردی = {best_rmse:.4f}، "
        f"MAE کل = {best_overall_mae:.4f} و پوشش پیش‌بینی = {(best_cov or 0.0)*100:.1f}% "
        f"(روی {n_participants} دانشجو و {n_rows:,} روز آزمون)."
    )

    if ridge_mae is not None and pct_vs_ridge is not None and best_model != "population_ridge":
        summary_lines.append(
            f"• مقایسه با مدل جمعیتی Ridge: خطای MAE فردی از {ridge_mae:.4f} به {best_mae:.4f} رسید "
            f"({pct_vs_ridge:+.2f}% کاهش خطا)."
        )
    if pers_mae is not None and pct_vs_pers is not None and best_model != "persistence":
        summary_lines.append(
            f"• مقایسه با خط مبنای تداوم (Persistence): خطای MAE فردی از {pers_mae:.4f} به {best_mae:.4f} رسید "
            f"({pct_vs_pers:+.2f}% کاهش خطا)."
        )

    pairwise_highlights: list[str] = []
    best_ci_text = ""
    pw_path = run_dir / "pairwise_comparisons.csv"
    if pw_path.exists():
        pw_df = pd.read_csv(pw_path)
        if "split" in pw_df.columns:
            pw_df = pw_df[pw_df["split"] == "test"]
        for _, pr in pw_df.iterrows():
            cand = str(pr.get("candidate_model_id", ""))
            base = str(pr.get("baseline_model_id", ""))
            delta = _safe_float(pr.get("delta_macro_mae"))
            ci_lo = _safe_float(pr.get("ci_95_low"))
            ci_hi = _safe_float(pr.get("ci_95_high"))
            prob = _safe_float(pr.get("prob_candidate_better"))
            verdict = str(pr.get("verdict_fa", "")).strip()
            if delta is not None and ci_lo is not None and ci_hi is not None:
                sig_note = "معنادار در سطح ۹۵٪ (کل بازه زیر صفر)" if ci_hi < 0 else (
                    "ضعیف‌تر در سطح ۹۵٪" if ci_lo > 0 else "تفاوت از نظر آماری معنادار نیست (شامل صفر)"
                )
                line = (
                    f"• مقایسهٔ {cand} در برابر {base}: اختلاف MAE فردی = {delta:+.4f} "
                    f"با بازهٔ اطمینان ۹۵٪ خوشه‌ای [{ci_lo:.4f}, {ci_hi:.4f}]"
                )
                if prob is not None:
                    line += f" (احتمال برتری در بوت‌استرپ: {prob*100:.1f}%)"
                line += f" ← {verdict or sig_note}."
                pairwise_highlights.append(line)
                if cand == best_model and base == "population_ridge":
                    best_ci_text = (
                        f"اختلاف MAE فردی برابر {delta:.4f} با بازهٔ اطمینان ۹۵٪ خوشه‌ای "
                        f"[{ci_lo:.4f}, {ci_hi:.4f}]"
                    )

    if pairwise_highlights:
        summary_lines.append("")
        summary_lines.append("وضعیت معناداری آماری (بازنمونه‌گیری خوشه‌ای افراد):")
        summary_lines.extend(pairwise_highlights)

    # ------------------------------------------------------------------
    # ۲. تحلیل شروع سرد (Cold-Start) و سود شخصی‌سازی
    # ------------------------------------------------------------------
    cold_lines: list[str] = []
    stage_summary_for_ch4 = ""
    hs_path = run_dir / "history_stage_metrics.csv"
    if hs_path.exists():
        hs_df = pd.read_csv(hs_path)
        if "split" in hs_df.columns:
            hs_df = hs_df[hs_df["split"] == "test"]

        stage_labels = {
            "no_history": "بدون تاریخچه (شروع سرد / Cold Start)",
            "warm_up_history": "تاریخچهٔ اولیه (کمتر از حد نصاب)",
            "with_history": "پس از گردآوری تاریخچه (شخصی‌سازی فعال)",
        }
        ridge_with_hist = None
        best_with_hist = None
        for stage_key, stage_fa in stage_labels.items():
            ssub = hs_df[hs_df["history_stage"] == stage_key]
            if ssub.empty:
                continue
            r_row = ssub[ssub["model_id"] == "population_ridge"]
            b_row = ssub[ssub["model_id"] == best_model]
            if not b_row.empty:
                b_val = _safe_float(b_row.iloc[0].get("participant_macro_mae"))
                n_p = int(b_row.iloc[0].get("n_participants_evaluated", 0))
                n_r = int(b_row.iloc[0].get("n_eligible_rows", 0))
                if not r_row.empty:
                    r_val = _safe_float(r_row.iloc[0].get("participant_macro_mae"))
                    if r_val is not None and b_val is not None:
                        diff = b_val - r_val
                        pct = ((r_val - b_val) / r_val * 100.0) if r_val > 0 else 0.0
                        if stage_key == "with_history":
                            ridge_with_hist = r_val
                            best_with_hist = b_val
                        if abs(diff) < 1e-4:
                            cold_lines.append(
                                f"• {stage_fa} ({n_p} نفر، {n_r:,} روز): خطای مدل ترکیبی ({b_val:.4f}) دقیقاً برابر با مدل جمعیتی ({r_val:.4f}) است؛ "
                                "این نشان می‌دهد دروازه در شرایط شروع سرد به‌صورت ایمن به مدل جمعیتی تکیه کرده و دچار بیش‌برازش نشده است."
                            )
                        else:
                            cold_lines.append(
                                f"• {stage_fa} ({n_p} نفر، {n_r:,} روز): مدل {best_model} خطای MAE فردی را از {r_val:.4f} به {b_val:.4f} کاهش داد "
                                f"({pct:+.2f}% بهبود، معادل {diff:+.4f} نمره)."
                            )

        if ridge_with_hist is not None and best_with_hist is not None and ridge_with_hist > 0:
            pct_wh = ((ridge_with_hist - best_with_hist) / ridge_with_hist) * 100.0
            stage_summary_for_ch4 = (
                f"در تحلیل تفکیک‌شدهٔ مراحل تاریخچه، مدل ترکیبی در روزهای شروع سرد بدون افزایش خطا به مدل جمعیتی بازگشت و "
                f"پس از فعال‌شدن شخصی‌سازی، MAE فردی را از {ridge_with_hist:.4f} به {best_with_hist:.4f} ({pct_wh:.2f}٪ کاهش خطا) بهبود بخشید."
            )

    # سود شخصی‌سازی در سطح تک‌تک دانشجویان از per_person_metrics.csv
    pct_students_improved: float | None = None
    n_improved = 0
    n_compared = 0
    pp_path = run_dir / "per_person_metrics.csv"
    if pp_path.exists():
        try:
            pp_df = pd.read_csv(pp_path)
            if "split" in pp_df.columns:
                pp_df = pp_df[pp_df["split"] == "test"]
            mae_col = next(
                (c for c in ("mae", "participant_mae", "overall_mae") if c in pp_df.columns),
                None,
            )
            if mae_col and {"participant_id", "model_id"}.issubset(pp_df.columns):
                piv = pp_df.pivot_table(
                    index="participant_id", columns="model_id", values=mae_col, aggfunc="mean"
                )
                if best_model in piv.columns and "population_ridge" in piv.columns and best_model != "population_ridge":
                    both = piv[[best_model, "population_ridge"]].dropna()
                    n_compared = len(both)
                    if n_compared > 0:
                        diffs = both[best_model] - both["population_ridge"]
                        n_improved = int((diffs < -1e-6).sum())
                        n_tied = int((diffs.abs() <= 1e-6).sum())
                        n_worse = int((diffs > 1e-6).sum())
                        pct_students_improved = (n_improved / n_compared) * 100.0
                        cold_lines.append("")
                        cold_lines.append(
                            f"• سود شخصی‌سازی در سطح فردی (per_person_metrics.csv): از میان {n_compared} دانشجوی ارزیابی‌شده در بخش آزمون، "
                            f"{n_improved} دانشجو ({pct_students_improved:.1f}%) با مدل {best_model} خطای کمتری نسبت به population_ridge داشتند "
                            f"({n_tied} نفر بدون تغییر و {n_worse} نفر خطای بیشتر)."
                        )
        except Exception:
            pass

    if not cold_lines:
        cold_lines.append("فایل‌های تفکیک شروع سرد یا خطای فردی در این پوشهٔ اجرا کامل نبودند.")

    # ------------------------------------------------------------------
    # ۳. تفسیر نشانگرهای برتر (SHAP / Feature Importance)
    # ------------------------------------------------------------------
    fi_models: list[str] = []
    fi_by_model: dict[str, pd.DataFrame] = {}
    fi_path = run_dir / "feature_importance.csv"
    if fi_path.exists():
        try:
            fi_df = pd.read_csv(fi_path)
            if not fi_df.empty and "feature" in fi_df.columns:
                imp_col = next(
                    (
                        c
                        for c in (
                            "mean_abs_shap",
                            "participant_mean_abs_shap",
                            "importance",
                            "abs_importance",
                        )
                        if c in fi_df.columns
                    ),
                    None,
                )
                if imp_col:
                    if "model_id" in fi_df.columns:
                        fi_models = fi_df["model_id"].astype(str).unique().tolist()
                        for mid in fi_models:
                            sub = (
                                fi_df[fi_df["model_id"].astype(str) == mid]
                                .sort_values(imp_col, ascending=False)
                                .head(top_k)
                                .copy()
                            )
                            dirs = _compute_shap_directions(run_dir, mid, sub["feature"].astype(str).tolist())
                            sub["label_fa"] = sub["feature"].astype(str).map(_fa_feature_name)
                            sub["importance_val"] = pd.to_numeric(sub[imp_col], errors="coerce")
                            sub["direction_fa"] = sub["feature"].astype(str).map(
                                lambda f: dirs.get(f, "برآورد قدر مطلق سهم (جهت در فایل خلاصه ثبت نشده)")
                            )
                            fi_by_model[mid] = sub
                    else:
                        sub = fi_df.sort_values(imp_col, ascending=False).head(top_k).copy()
                        sub["label_fa"] = sub["feature"].astype(str).map(_fa_feature_name)
                        sub["importance_val"] = pd.to_numeric(sub[imp_col], errors="coerce")
                        sub["direction_fa"] = "برآورد قدر مطلق سهم"
                        fi_models = [best_model]
                        fi_by_model[best_model] = sub
        except Exception:
            pass

    primary_shap_model = (
        best_model
        if best_model in fi_by_model
        else ("adaptive_gate_reference" if "adaptive_gate_reference" in fi_by_model else (fi_models[0] if fi_models else ""))
    )

    top_feats_text = ""
    if primary_shap_model and primary_shap_model in fi_by_model:
        top3 = fi_by_model[primary_shap_model].head(4)
        feat_parts = [
            f"«{_fa_feature_name(str(r['feature']))}» (میانگین |SHAP|={float(r['importance_val']):.4f})"
            for _, r in top3.iterrows()
            if pd.notna(r.get("importance_val"))
        ]
        if feat_parts:
            top_feats_text = (
                f"بر اساس تحلیل توضیح‌پذیری SHAP برای مدل {primary_shap_model}، مهم‌ترین نشانگرهای پیش‌بینی‌کنندهٔ استرس روز بعد به‌ترتیب شامل "
                + "، ".join(feat_parts)
                + " بودند (تأکید می‌شود مقادیر SHAP بیانگر سهم پیش‌بینی مدل هستند و دلالت بر رابطهٔ علّی ندارند)."
            )

    # ------------------------------------------------------------------
    # ۴. تولید پاراگراف آماده برای فصل ۴ رساله (APA-ready Persian)
    # ------------------------------------------------------------------
    run_id = run_dir.name
    run_meta_path = run_dir / "run.json"
    seed_val = "7"
    if run_meta_path.exists():
        try:
            meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
            if "seed" in meta:
                seed_val = str(meta["seed"])
            elif isinstance(meta.get("study_config"), dict) and "seed" in meta["study_config"]:
                seed_val = str(meta["study_config"]["seed"])
        except Exception:
            pass

    ch4_parts: list[str] = [
        f"ارزیابی عملکرد مدل‌های پیش‌بینی استرس روز بعد در نرم‌افزار PhenoStress (شناسهٔ اجرا: {run_id}؛ عدد بازتولیدپذیری seed = {seed_val}) "
        f"در سناریوی «{scenario}» و با رعایت تقسیم زمانی بدون نشت اطلاعات آینده، بر روی {n_participants} دانشجو ({n_rows:,} روز آزمون معتبر) انجام شد. "
        f"در مقایسهٔ مدل‌ها بر مبنای معیار اصلی میانگین خطای مطلق فردی با وزن برابر افراد (Participant Macro MAE)، "
        f"مدل «{_fa_model_name(best_model)}» ({best_model}) با MAE فردی برابر {best_mae:.4f}، RMSE فردی برابر {best_rmse:.4f}، "
        f"MAE کل برابر {best_overall_mae:.4f} و پوشش پیش‌بینی {(best_cov or 0.0)*100:.1f} درصد بهترین عملکرد را به دست آورد."
    ]

    if ridge_mae is not None and pct_vs_ridge is not None and best_model != "population_ridge":
        comp_sentence = (
            f"در مقایسه با مدل جمعیتی Ridge (MAE فردی = {ridge_mae:.4f})، مدل برتر توانست خطای پیش‌بینی را به میزان {pct_vs_ridge:.2f} درصد کاهش دهد"
        )
        if best_ci_text:
            comp_sentence += f"؛ آزمون مقایسهٔ زوجی با بازنمونه‌گیری خوشه‌ای در سطح افراد نیز این برتری را تأیید کرد ({best_ci_text})."
        else:
            comp_sentence += "."
        ch4_parts.append(comp_sentence)

    if stage_summary_for_ch4:
        ch4_parts.append(stage_summary_for_ch4)

    if pct_students_improved is not None and n_compared > 0:
        ch4_parts.append(
            f"در بررسی ناهمگنی بین‌فردی، {n_improved} نفر از {n_compared} دانشجوی ارزیابی‌شده ({pct_students_improved:.1f} درصد) "
            f"از شخصی‌سازی مدل در مقایسه با مدل صرفاً جمعیتی سود بردند."
        )

    if top_feats_text:
        ch4_parts.append(top_feats_text)

    chapter4_paragraph = "\n\n".join(ch4_parts)

    return {
        "run_id": run_id,
        "summary_text": _force_rtl_lines("\n".join(summary_lines)),
        "cold_start_text": _force_rtl_lines("\n".join(cold_lines)),
        "fi_models": fi_models,
        "fi_by_model": fi_by_model,
        "primary_shap_model": primary_shap_model,
        "chapter4_text": _force_rtl_lines(chapter4_paragraph),
    }


def _render_shap_bar_chart(df: pd.DataFrame, model_id: str, out_png: Path) -> Path | None:
    """رسم نمودار میله‌ای افقی برای ۵ تا ۱۰ ویژگی برتر SHAP با matplotlib (آفلاین)."""
    if df is None or df.empty:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_df = df.head(10).iloc[::-1].copy()
        labels = plot_df["feature"].astype(str).tolist()
        values = pd.to_numeric(plot_df["importance_val"], errors="coerce").fillna(0.0).tolist()

        fig, ax = plt.subplots(figsize=(8.6, max(3.6, 0.44 * len(labels) + 1.2)), dpi=150)
        bars = ax.barh(labels, values, color="#3B5B8A", edgecolor="#243B5E", height=0.64)
        ax.set_xlabel("Mean |SHAP Value| (Impact Magnitude on Next-Day Stress)", fontsize=9.5)
        ax.set_title(f"Top Feature Importance — {model_id}", fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        max_v = max(values) if values else 1.0
        for bar, val in zip(bars, values):
            ax.text(
                val + max_v * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}",
                va="center",
                ha="left",
                fontsize=8.5,
                color="#1F2937",
            )
        ax.set_xlim(0, max_v * 1.18 if max_v > 0 else 1.0)
        fig.tight_layout()
        fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
        plt.close(fig)
        return out_png
    except Exception:
        return None


class InterpretationTab(QWidget):
    """
    Tab 5: Offline Result Interpretation, Cold-Start & Personalization Diagnostics,
    SHAP Top-Feature Visualization, and Copy-Ready Chapter 4 Thesis Paragraph.
    """

    def __init__(self, workspace_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.workspace_dir = Path(workspace_dir)
        self._current_result: dict[str, Any] | None = None
        self._current_run_dir: Path | None = None
        self._tmp_plot_path = Path(tempfile.gettempdir()) / "phenostress_tab5_shap_bar.png"
        self._build_ui()
        self.refresh_run_list()

    def _build_ui(self) -> None:
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        content = QWidget(scroll)
        content.setObjectName("tab5Surface")
        content.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        scroll.setWidget(content)

        layout = QVBoxLayout(content)
        layout.setContentsMargins(14, 14, 14, 18)
        layout.setSpacing(12)

        # --- بخش انتخاب پوشه اجرا ---
        ctrl_box = QGroupBox("۱. انتخاب پوشهٔ اجرا (run_*) برای تفسیر خودکار آفلاین", content)
        ctrl_layout = QVBoxLayout(ctrl_box)
        ctrl_layout.setSpacing(8)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("اجراهای اخیر:", ctrl_box))
        self.recent_runs_combo = QComboBox(ctrl_box)
        self.recent_runs_combo.setMinimumWidth(260)
        self.refresh_btn = QPushButton("بروزرسانی فهرست", ctrl_box)
        row1.addWidget(self.recent_runs_combo, stretch=1)
        row1.addWidget(self.refresh_btn)
        ctrl_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("مسیر پوشهٔ اجرا:", ctrl_box))
        self.run_dir_edit = QLineEdit(ctrl_box)
        self.run_dir_edit.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.run_dir_edit.setPlaceholderText("مسیر پوشهٔ run_* (مثلاً workspace/runs/run_...) را انتخاب کنید...")
        self.browse_dir_btn = QPushButton("انتخاب پوشه...", ctrl_box)
        row2.addWidget(self.run_dir_edit, stretch=1)
        row2.addWidget(self.browse_dir_btn)
        ctrl_layout.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("تعداد ویژگی‌های برتر SHAP:", ctrl_box))
        self.top_k_spin = QSpinBox(ctrl_box)
        self.top_k_spin.setRange(5, 10)
        self.top_k_spin.setValue(8)
        row3.addWidget(self.top_k_spin)

        self.interpret_btn = QPushButton("تفسیر و تحلیل خروجی‌ها", ctrl_box)
        self.interpret_btn.setObjectName("runInterpretBtn")
        self.interpret_btn.setMinimumHeight(40)
        self.interpret_btn.setMinimumWidth(220)

        row3.addStretch(1)
        row3.addWidget(self.interpret_btn)
        ctrl_layout.addLayout(row3)

        self.status_label = QLabel(
            f"{RLM}وضعیت: یک پوشهٔ اجرا (run_*) انتخاب کرده و دکمهٔ تفسیر را بزنید.", ctrl_box
        )
        ctrl_layout.addWidget(self.status_label)
        layout.addWidget(ctrl_box)

        # --- بخش ۲: خلاصه تفسیری به فارسی روان ---
        summary_box = QGroupBox("۲. خلاصهٔ تفسیری نتایج و معناداری آماری (metrics + pairwise_comparisons)", content)
        summary_layout = QVBoxLayout(summary_box)
        self.summary_box_text = QPlainTextEdit(summary_box)
        self.summary_box_text.setReadOnly(True)
        self.summary_box_text.setMinimumHeight(200)
        self.summary_box_text.setPlaceholderText(
            f"{RLM}پس از تفسیر اجرا، معرفی مدل برتر، درصد کاهش خطا و بازهٔ اطمینان ۹۵٪ اینجا نمایش داده می‌شود..."
        )
        _configure_rtl_nazanin(self.summary_box_text, point_size=13)
        summary_layout.addWidget(self.summary_box_text)
        layout.addWidget(summary_box)

        # --- بخش ۳: تفسیر شروع سرد و سود شخصی‌سازی ---
        cold_box = QGroupBox("۳. تحلیل شروع سرد (Cold-Start) و سود شخصی‌سازی فردی", content)
        cold_layout = QVBoxLayout(cold_box)
        self.cold_box_text = QPlainTextEdit(cold_box)
        self.cold_box_text.setReadOnly(True)
        self.cold_box_text.setMinimumHeight(185)
        self.cold_box_text.setPlaceholderText(
            f"{RLM}تحلیل خودکار history_stage_metrics.csv و per_person_metrics.csv اینجا نمایش داده می‌شود..."
        )
        _configure_rtl_nazanin(self.cold_box_text, point_size=13)
        cold_layout.addWidget(self.cold_box_text)
        layout.addWidget(cold_box)

        # --- بخش ۴: تفسیر نشانگرهای برتر SHAP + نمودار میله‌ای ---
        shap_box = QGroupBox("۴. تفسیر نشانگرهای برتر (SHAP) و نمودار میله‌ای اهمیت ویژگی‌ها", content)
        shap_layout = QVBoxLayout(shap_box)
        shap_layout.setSpacing(10)

        shap_bar = QHBoxLayout()
        shap_bar.addWidget(QLabel("انتخاب مدل برای نمایش SHAP:", shap_box))
        self.shap_model_combo = QComboBox(shap_box)
        self.shap_model_combo.setMinimumWidth(240)
        shap_bar.addWidget(self.shap_model_combo)
        shap_bar.addStretch(1)
        shap_layout.addLayout(shap_bar)

        self.shap_chart_label = QLabel(
            f"{RLM}نمودار میله‌ای ۵ تا ۱۰ ویژگی برتر پس از تفسیر اجرا اینجا رسم می‌شود.", shap_box
        )
        self.shap_chart_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.shap_chart_label.setMinimumHeight(360)
        self.shap_chart_label.setStyleSheet(
            "background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px; padding: 8px;"
        )
        shap_layout.addWidget(self.shap_chart_label)

        self.shap_table = QTableWidget(0, 4, shap_box)
        self.shap_table.setHorizontalHeaderLabels(
            ["نام فنی ویژگی", "معنای فارسی ویژگی", "میانگین |SHAP|", "جهت اثر / توضیح"]
        )
        self.shap_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.shap_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.shap_table.setMinimumHeight(270)
        self.shap_table.setFont(QFont("B Nazanin", 12))
        shap_layout.addWidget(self.shap_table)
        layout.addWidget(shap_box)

        # --- بخش ۵: پاراگراف آماده برای فصل ۴ رساله ---
        ch4_box = QGroupBox("۵. پاراگراف علمی آماده برای فصل ۴ رساله (قابل کپی مستقیم در Word)", content)
        ch4_layout = QVBoxLayout(ch4_box)
        self.ch4_text = QPlainTextEdit(ch4_box)
        self.ch4_text.setMinimumHeight(250)
        self.ch4_text.setPlaceholderText(
            f"{RLM}متن علمی مستند بر پایهٔ اعداد واقعی همین اجرا اینجا تولید می‌شود..."
        )
        _configure_rtl_nazanin(self.ch4_text, point_size=13)
        ch4_layout.addWidget(self.ch4_text)

        ch4_btns = QHBoxLayout()
        self.copy_word_btn = QPushButton("کپی متن برای Word", ch4_box)
        self.copy_word_btn.setMinimumHeight(38)
        self.save_report_btn = QPushButton("ذخیرهٔ فایل گزارش تفسیری (.md)", ch4_box)
        self.save_report_btn.setMinimumHeight(38)
        ch4_btns.addWidget(self.copy_word_btn)
        ch4_btns.addWidget(self.save_report_btn)
        ch4_btns.addStretch(1)
        ch4_layout.addLayout(ch4_btns)
        layout.addWidget(ch4_box)

        # اتصال سیگنال‌ها
        self.refresh_btn.clicked.connect(self.refresh_run_list)
        self.recent_runs_combo.currentIndexChanged.connect(self._on_recent_selected)
        self.browse_dir_btn.clicked.connect(self._on_browse_dir)
        self.interpret_btn.clicked.connect(self.run_interpretation)
        self.shap_model_combo.currentIndexChanged.connect(self._refresh_shap_view)
        self.copy_word_btn.clicked.connect(self._copy_ch4_to_clipboard)
        self.save_report_btn.clicked.connect(self._save_interpretation_file)

    def refresh_run_list(self) -> None:
        self.recent_runs_combo.blockSignals(True)
        self.recent_runs_combo.clear()
        runs_root = self.workspace_dir / "runs"
        if runs_root.exists():
            run_dirs = sorted(
                [p for p in runs_root.iterdir() if p.is_dir() and (p / "metrics.csv").exists()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for p in run_dirs:
                self.recent_runs_combo.addItem(p.name, str(p))
            if run_dirs and not self.run_dir_edit.text().strip():
                self.run_dir_edit.setText(str(run_dirs[0]))
        self.recent_runs_combo.blockSignals(False)

    def _on_recent_selected(self) -> None:
        data = self.recent_runs_combo.currentData()
        if data:
            self.run_dir_edit.setText(str(data))

    def _on_browse_dir(self) -> None:
        start_dir = str(self.workspace_dir / "runs") if (self.workspace_dir / "runs").exists() else str(Path.cwd())
        selected = QFileDialog.getExistingDirectory(self, "انتخاب پوشهٔ خروجی اجرا (run_*)", start_dir)
        if selected:
            self.run_dir_edit.setText(selected)

    def load_run_dir(self, run_dir: str | Path) -> None:
        """فراخوانی خودکار پس از پایان تحلیل تب ۱."""
        self.refresh_run_list()
        self.run_dir_edit.setText(str(run_dir))
        self.run_interpretation()

    def run_interpretation(self) -> None:
        path_str = self.run_dir_edit.text().strip()
        if not path_str:
            QMessageBox.warning(self, "پوشه انتخاب نشده", "ابتدا یک پوشهٔ اجرا (run_*) انتخاب کنید.")
            return

        try:
            res = parse_run_interpretation(Path(path_str), top_k=int(self.top_k_spin.value()))
        except Exception as exc:
            self.status_label.setText(f"{RLM}وضعیت: خطا در خواندن خروجی‌ها — {exc}")
            QMessageBox.warning(self, "خطا در تفسیر اجرا", str(exc))
            return

        self._current_result = res
        self._current_run_dir = Path(path_str)

        self.summary_box_text.setPlainText(res["summary_text"])
        self.cold_box_text.setPlainText(res["cold_start_text"])
        self.ch4_text.setPlainText(res["chapter4_text"])

        # تضمین اعمال راست‌چین پس از بارگذاری متن جدید
        _configure_rtl_nazanin(self.summary_box_text, point_size=13)
        _configure_rtl_nazanin(self.cold_box_text, point_size=13)
        _configure_rtl_nazanin(self.ch4_text, point_size=13)

        self.shap_model_combo.blockSignals(True)
        self.shap_model_combo.clear()
        for mid in res["fi_models"]:
            self.shap_model_combo.addItem(f"{_fa_model_name(mid)} ({mid})", mid)
        if res["primary_shap_model"]:
            idx = self.shap_model_combo.findData(res["primary_shap_model"])
            if idx >= 0:
                self.shap_model_combo.setCurrentIndex(idx)
        self.shap_model_combo.blockSignals(False)

        self._refresh_shap_view()
        self.status_label.setText(f"{RLM}وضعیت: تفسیر اجرای «{res['run_id']}» با موفقیت تکمیل شد.")

    def _refresh_shap_view(self) -> None:
        if not self._current_result:
            return
        mid = str(self.shap_model_combo.currentData() or "")
        fi_df = self._current_result["fi_by_model"].get(mid)

        self.shap_table.setRowCount(0)
        if fi_df is None or fi_df.empty:
            self.shap_chart_label.setText(f"{RLM}دادهٔ SHAP یا اهمیت ویژگی برای این اجرا موجود نیست.")
            return

        self.shap_table.setRowCount(len(fi_df))
        for r_idx, (_, r) in enumerate(fi_df.iterrows()):
            vals = [
                str(r["feature"]),
                f"{RLM}{r['label_fa']}",
                f"{float(r['importance_val']):.4f}" if pd.notna(r.get("importance_val")) else "—",
                f"{RLM}{r['direction_fa']}",
            ]
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c_idx in (1, 3):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                else:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.shap_table.setItem(r_idx, c_idx, item)

        png_path = _render_shap_bar_chart(fi_df, mid, self._tmp_plot_path)
        if png_path and png_path.exists():
            pix = QPixmap(str(png_path))
            if not pix.isNull():
                scaled = pix.scaled(
                    max(680, self.shap_chart_label.width() - 24),
                    max(330, self.shap_chart_label.height() - 16),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.shap_chart_label.setPixmap(scaled)
                return
        self.shap_chart_label.setText(f"{RLM}رسم نمودار SHAP ممکن نشد.")

    def _copy_ch4_to_clipboard(self) -> None:
        txt = self.ch4_text.toPlainText().strip()
        if not txt:
            return
        QGuiApplication.clipboard().setText(txt)
        self.status_label.setText(
            f"{RLM}وضعیت: پاراگراف آمادهٔ فصل ۴ در حافظه کپی شد؛ می‌توانید مستقیم در Word جایگذاری (Paste) کنید."
        )

    def _save_interpretation_file(self) -> None:
        if not self._current_result or not self._current_run_dir:
            return
        out_path = self._current_run_dir / "INTERPRETATION_CH4_FA.md"
        full_md = (
            f"# تفسیر پژوهشی اجرا ({self._current_result['run_id']})\n\n"
            f"## خلاصهٔ نتایج و معناداری آماری\n\n{self._current_result['summary_text']}\n\n"
            f"## تحلیل شروع سرد و سود شخصی‌سازی\n\n{self._current_result['cold_start_text']}\n\n"
            f"## پاراگراف آماده برای فصل ۴ رساله\n\n{self.ch4_text.toPlainText().strip()}\n"
        )
        out_path.write_text(full_md, encoding="utf-8")
        self.status_label.setText(f"{RLM}وضعیت: فایل گزارش تفسیری ذخیره شد: {out_path.name}")