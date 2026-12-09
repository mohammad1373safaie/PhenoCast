from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from phenostress.contracts.models import (
    ArtifactManifest,
    ExperimentResult,
    ExportConfig,
    FeatureSet,
    QualityReport,
)


def _format_float(val: Any) -> str:
    if val is None or pd.isna(val):
        return "ناموجود"
    return f"{float(val):.4f}"


def _render_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_داده‌ای برای نمایش در این بخش وجود ندارد._"

    lines = [
        "| مدل | معیار اصلی MAE فردی | RMSE فردی | MAE کل | پوشش پیش‌بینی | تعداد افراد | تعداد روز ارزیابی‌شده |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in df.iterrows():
        cov = (
            f"{float(row['coverage_rate']) * 100:.1f}%"
            if pd.notna(row["coverage_rate"])
            else "ناموجود"
        )
        lines.append(
            f"| `{row['model_id']}` "
            f"| {_format_float(row['participant_macro_mae'])} "
            f"| {_format_float(row['participant_macro_rmse'])} "
            f"| {_format_float(row['overall_mae'])} "
            f"| {cov} "
            f"| {int(row['n_participants_evaluated'])} "
            f"| {int(row['n_eligible_rows'])} |"
        )
    return "\n".join(lines)


def _render_pairwise_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_مقایسهٔ زوجی برای این اجرا محاسبه نشده است._"

    lines = [
        "| مدل نامزد | خط مبنا | اختلاف MAE فردی (نامزد − مبنا) | بازهٔ اطمینان ۹۵٪ خوشه‌ای | افراد مشترک | روز مشترک | تفسیر صادقانه |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for _, row in df.iterrows():
        ci_str = f"[{_format_float(row['ci_95_low'])}, {_format_float(row['ci_95_high'])}]"
        lines.append(
            f"| `{row['candidate_model_id']}` "
            f"| `{row['baseline_model_id']}` "
            f"| {_format_float(row['delta_macro_mae'])} "
            f"| `{ci_str}` "
            f"| {int(row['n_common_participants'])} "
            f"| {int(row['n_common_rows'])} "
            f"| {row['verdict_fa']} |"
        )
    return "\n".join(lines)


def _render_history_stage_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return ""

    stage_labels = {
        "no_history": "بدون تاریخچه (Cold Start)",
        "warm_up_history": "تاریخچهٔ اولیه (کمتر از حد نصاب)",
        "with_history": "پس از چند روز تاریخچه (شخصی‌سازی فعال)",
    }
    lines = [
        "| مرحلهٔ تاریخچه | مدل | MAE فردی | RMSE فردی | پوشش | تعداد افراد | روزهای آزمون |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in df.iterrows():
        cov = (
            f"{float(row['coverage_rate']) * 100:.1f}%"
            if pd.notna(row["coverage_rate"])
            else "ناموجود"
        )
        stage_fa = stage_labels.get(str(row["history_stage"]), str(row["history_stage"]))
        lines.append(
            f"| {stage_fa} "
            f"| `{row['model_id']}` "
            f"| {_format_float(row['participant_macro_mae'])} "
            f"| {_format_float(row['participant_macro_rmse'])} "
            f"| {cov} "
            f"| {int(row['n_participants_evaluated'])} "
            f"| {int(row['n_eligible_rows'])} |"
        )
    return "\n".join(lines)


def _render_shap_importance_section(fi_df: pd.DataFrame | None) -> str:
    if fi_df is None or fi_df.empty:
        return ""

    global_df = fi_df[fi_df["scope"] == "global"].copy()
    if global_df.empty:
        return ""

    blocks: list[str] = [
        "## ۶. توضیح‌پذیری و اهمیت ویژگی‌ها با SHAP (پس‌زمینه صرفاً از آموزش)\n",
        "توجه علمی (بند ۱۳): مقادیر SHAP صرفاً سهم هر ویژگی در خروجی مدلِ مشخص‌شده را توضیح می‌دهند و آزمون علیت یا اثبات علت روان‌شناختی نیستند. گزارش هر مدل به صورت مجزا ارائه شده است.\n",
    ]
    for model_id, grp in global_df.groupby("model_id", sort=False):
        top = grp.sort_values("rank").head(6)
        method = str(top["explainer_method"].iloc[0])
        blocks.append(f"### مدل `{model_id}` (روش: `{method}`)\n")
        blocks.append("| رتبه | ویژگی | میانگین قدر مطلق SHAP | میانگین فردی |SHAP| | پایداری بین برش‌ها (SD) |")
        blocks.append("|---:|---|---:|---:|---:|")
        for _, r in top.iterrows():
            blocks.append(
                f"| {int(r['rank'])} | `{r['feature_name']}` "
                f"| {_format_float(r['mean_abs_shap'])} "
                f"| {_format_float(r['participant_macro_mean_abs_shap'])} "
                f"| {_format_float(r['fold_stability_std'])} |"
            )
        blocks.append("")
    return "\n".join(blocks) + "\n"


def _generate_persian_report(
    result: ExperimentResult,
    quality_report: QualityReport | None,
) -> str:
    meta = result.run_metadata
    cfg = meta.get("config", {})
    split_s = meta.get("split_summary", {})
    fitted = meta.get("fitted_parameters", {})
    is_synthetic = result.data_mode == "synthetic"
    scenario = meta.get("evaluation_scenario", "known_participant_future")

    banner = ""
    if is_synthetic:
        banner = (
            "> **هشدار صریح دادهٔ مصنوعی (SYNTHETIC):** "
            "این اجرا روی دادهٔ **مصنوعی** تولیدشده توسط شبیه‌ساز انجام شده است. "
            "نتایج زیر صرفاً برای بررسی صحت فنی و بازتولیدپذیری نرم‌افزار هستند و یافتهٔ پژوهشی واقعی محسوب نمی‌شوند.\n\n"
        )

    metrics_df = result.metrics if result.metrics is not None else pd.DataFrame()
    test_metrics = (
        metrics_df[metrics_df["split"] == "test"].copy() if not metrics_df.empty else pd.DataFrame()
    )
    val_metrics = (
        metrics_df[metrics_df["split"] == "validation"].copy()
        if not metrics_df.empty
        else pd.DataFrame()
    )

    if not test_metrics.empty:
        test_metrics.sort_values("participant_macro_mae", inplace=True, na_position="last")
    if not val_metrics.empty:
        val_metrics.sort_values("participant_macro_mae", inplace=True, na_position="last")

    qc_block = ""
    if quality_report is not None:
        s = quality_report.summary
        qc_block = (
            f"- تعداد کل ردیف‌های ورودی: **{s.get('total_rows', 0)}**\n"
            f"- تعداد شرکت‌کنندگان یکتا: **{s.get('participant_count', 0)}**\n"
            f"- مجموع روزهای تقویمی شرکت‌کنندگان: **{s.get('total_participant_calendar_days', 0)}**\n"
            f"- روزهای تقویمی گمشده (بازسازی‌شده): **{s.get('missing_calendar_days', 0)}**\n"
            f"- تعداد روزهای دارای نمرهٔ استرس مشاهده‌شده: **{s.get('observed_stress_rows', 0)}**\n"
            f"- تعداد روزهای فاقد پوشش حسگر (NaN): **{s.get('missing_coverage_rows', 0)}**\n"
        )

    history_block = ""
    if result.history_stage_metrics is not None and not result.history_stage_metrics.empty:
        history_block = (
            "## ۴. تفکیک عملکرد آزمون بر اساس سابقهٔ فرد (بدون تاریخچه در برابر پس از چند روز تاریخچه)\n\n"
            f"{_render_history_stage_table(result.history_stage_metrics)}\n\n"
        )

    pairwise_block = (
        "## ۵. مقایسهٔ زوجی منصفانه روی روزهای مشترک (بازنمونه‌گیری خوشه‌ای افراد)\n\n"
        "مقدار منفی اختلاف (`نامزد − مبنا`) به معنی خطای کمتر مدل نامزد و مقدار مثبت به معنی عملکرد ضعیف‌تر نسبت به خط مبنا است.\n\n"
        f"{_render_pairwise_table(result.pairwise_comparisons)}\n\n"
    )

    shap_block = _render_shap_importance_section(result.feature_importance)

    warnings_list = meta.get("warnings", [])
    warnings_md = (
        "\n".join(f"- {w}" for w in warnings_list)
        if warnings_list
        else "- هشداری ثبت نشده است."
    )

    open_decisions = meta.get("open_research_decisions", {})
    open_md = ""
    if open_decisions:
        unresolved = [k for k, v in open_decisions.items() if str(v).upper() == "TO_BE_DEFINED"]
        if unresolved:
            open_md = (
                "### تصمیم‌های باز پژوهش (`TO_BE_DEFINED`):\n"
                + "\n".join(f"- `{k}`: `TO_BE_DEFINED`" for k in unresolved)
                + "\n\n"
            )

    beta_str = ", ".join(f"{b:.4f}" for b in fitted.get("adaptive_gate_beta", []))
    scenario_fa = (
        "تعمیم به دانشجوی جدید (بدون حضور در آموزش جمعیتی و تنظیم پارامترها)"
        if scenario == "unseen_participant"
        else "پیش‌بینی آیندهٔ افراد شناخته‌شده"
    )

    return (
        f"# گزارش اجرای آزمایش PhenoStress\n\n"
        f"{banner}"
        f"## ۱. مشخصات کلی و بازتولیدپذیری\n\n"
        f"- شناسهٔ اجرا (`run_id`): `{result.run_id}`\n"
        f"- حالت داده (`data_mode`): **{meta.get('data_mode_fa', result.data_mode)}** (`{result.data_mode}`)\n"
        f"- سناریوی ارزیابی (`scenario`): **{scenario_fa}** (`{scenario}`)\n"
        f"- طرح برش (`split`): `{meta.get('evaluation_split_mode', '')}` | تعداد برش‌ها: **{meta.get('n_folds', 1)}**\n"
        f"- شناسهٔ مطالعه (`study_id`): `{cfg.get('study_id', '')}`\n"
        f"- سازهٔ هدف (`construct`): `{cfg.get('target', {}).get('construct', '')}`\n"
        f"- شناسهٔ سنجه (`instrument_id`): `{cfg.get('target', {}).get('instrument_id', '')}`\n"
        f"- وضعیت ارزیابی زمانی: **{meta.get('evaluation_mode', '')}**\n"
        f"- عدد تصادفی ثابت (`seed`): `{cfg.get('seed', '')}`\n"
        f"- نسخهٔ نرم‌افزار: `{meta.get('software_version', '')}` | نسخهٔ موتور مدل: `{meta.get('model_engine_version', '')}`\n"
        f"- هش تنظیمات (`config_hash`): `{meta.get('config_hash', '')[:16]}...`\n"
        f"- زمان اجرا: `{meta.get('runtime_seconds', 0)} ثانیه`\n\n"
        f"## ۲. خلاصهٔ کیفیت داده و برش زمانی\n\n"
        f"{qc_block}"
        f"- بازهٔ زمانی کل: `{split_s.get('train_start_date', '')}` تا `{split_s.get('last_origin_date', '')}` ({split_s.get('total_calendar_days', 0)} روز تقویمی)\n"
        f"- مجموع سطرهای حذف‌شده در مرز آموزش/اعتبارسنجی (`purged`): **{split_s.get('n_purged_train_val', 0)}**\n"
        f"- مجموع سطرهای حذف‌شده در مرز اعتبارسنجی/آزمون (`purged`): **{split_s.get('n_purged_val_test', 0)}**\n"
        f"- مجموع جفت‌روزهای واجد هدف (آموزش / اعتبارسنجی / آزمون): "
        f"**{split_s.get('n_train_eligible', 0)} / {split_s.get('n_val_eligible', 0)} / {split_s.get('n_test_eligible', 0)}**\n\n"
        f"## ۳. نتایج بخش آزمون (Test — جدا از توسعه)\n\n"
        f"معیار اصلی: **میانگین MAE فردی با وزن برابر افراد (`participant_macro_mae`)**.\n\n"
        f"{_render_markdown_table(test_metrics)}\n\n"
        f"{history_block}"
        f"{pairwise_block}"
        f"{shap_block}"
        f"## ۷. نتایج بخش اعتبارسنجی (Validation — مرحلهٔ توسعه)\n\n"
        f"{_render_markdown_table(val_metrics)}\n\n"
        f"## ۸. پارامترهای برازش‌شدهٔ برش اول و نکات روش‌شناختی\n\n"
        f"- سهم شخصی ثابت منتخب روی اعتبارسنجی (`fixed_personal_weight`): `{fitted.get('fixed_personal_weight', '')}`\n"
        f"- ضرایب تابع سهم تطبیقی (`adaptive_gate_beta`): `[{beta_str}]`\n"
        f"- تفاوت میان «عدم تولید پیش‌بینی» (`invalid_reason=missing_predictor`)، "
        f"«نبود نمرهٔ واقعی» (`invalid_reason=missing_target`) و «خطای کم» در `predictions.csv` حفظ شده است.\n"
        f"- اگر مدل پیشنهادی عملکردی ضعیف‌تر از رقیب داشته باشد، نتیجه بدون هیچ‌گونه دستکاری گزارش می‌شود (`SCI01`).\n\n"
        f"{open_md}"
        f"### هشدارها:\n{warnings_md}\n"
    )


def export_report(
    run_id: str,
    export_config: ExportConfig,
    experiment_result: ExperimentResult | None = None,
    quality_report: QualityReport | None = None,
    feature_set: FeatureSet | None = None,
) -> ArtifactManifest:
    """
    Core contract: export_report(run_id, export_config) -> ArtifactManifest.
    Writes reproducible Section 17 artifacts + Phase 4 SHAP artifacts
    (`shap_values.parquet`, `feature_importance.csv`) into a dedicated run folder.
    """
    out_dir = Path(export_config.output_dir) / run_id
    warnings: list[str] = []
    errors: list[str] = []

    if experiment_result is None:
        run_json = out_dir / "run.json"
        if not run_json.exists():
            return ArtifactManifest(
                status="error",
                run_id=run_id,
                output_dir=str(out_dir),
                errors=[
                    f"نتیجهٔ اجرای '{run_id}' در حافظه یا در مسیر '{out_dir}' یافت نشد."
                ],
            )
        artifacts = {p.name: str(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
        with run_json.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        return ArtifactManifest(
            status="ok",
            run_id=run_id,
            output_dir=str(out_dir),
            artifacts=artifacts,
            data_mode=meta.get("data_mode", "synthetic"),
        )

    if experiment_result.status == "error":
        return ArtifactManifest(
            status="error",
            run_id=run_id,
            output_dir=str(out_dir),
            data_mode=experiment_result.data_mode,
            errors=["اجرای ناقص یا دارای خطا نمی‌تواند به عنوان گزارش کامل‌شده ذخیره شود."]
            + list(experiment_result.errors),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}

    metrics_path = out_dir / "metrics.csv"
    if experiment_result.metrics is not None:
        experiment_result.metrics.to_csv(metrics_path, index=False, encoding="utf-8")
        artifacts["metrics.csv"] = str(metrics_path)

    per_person_path = out_dir / "per_person_metrics.csv"
    if experiment_result.per_person_metrics is not None:
        experiment_result.per_person_metrics.to_csv(per_person_path, index=False, encoding="utf-8")
        artifacts["per_person_metrics.csv"] = str(per_person_path)

    predictions_path = out_dir / "predictions.csv"
    if experiment_result.predictions is not None:
        experiment_result.predictions.to_csv(predictions_path, index=False, encoding="utf-8")
        artifacts["predictions.csv"] = str(predictions_path)

    if (
        experiment_result.pairwise_comparisons is not None
        and not experiment_result.pairwise_comparisons.empty
    ):
        pw_path = out_dir / "pairwise_comparisons.csv"
        experiment_result.pairwise_comparisons.to_csv(pw_path, index=False, encoding="utf-8")
        artifacts["pairwise_comparisons.csv"] = str(pw_path)

    if (
        experiment_result.history_stage_metrics is not None
        and not experiment_result.history_stage_metrics.empty
    ):
        hs_path = out_dir / "history_stage_metrics.csv"
        experiment_result.history_stage_metrics.to_csv(hs_path, index=False, encoding="utf-8")
        artifacts["history_stage_metrics.csv"] = str(hs_path)

    # Phase 4 SHAP outputs: shap_values.parquet & feature_importance.csv
    if experiment_result.shap_values is not None and not experiment_result.shap_values.empty:
        if export_config.include_parquet:
            try:
                shap_path = out_dir / "shap_values.parquet"
                experiment_result.shap_values.to_parquet(shap_path, index=False)
                artifacts["shap_values.parquet"] = str(shap_path)
            except Exception as exc:
                warnings.append(
                    f"ذخیرهٔ shap_values.parquet با خطا مواجه شد و نسخهٔ CSV جایگزین شد: {exc}"
                )
                shap_csv = out_dir / "shap_values.csv"
                experiment_result.shap_values.to_csv(shap_csv, index=False, encoding="utf-8")
                artifacts["shap_values.csv"] = str(shap_csv)
        else:
            shap_csv = out_dir / "shap_values.csv"
            experiment_result.shap_values.to_csv(shap_csv, index=False, encoding="utf-8")
            artifacts["shap_values.csv"] = str(shap_csv)

    if (
        experiment_result.feature_importance is not None
        and not experiment_result.feature_importance.empty
    ):
        fi_path = out_dir / "feature_importance.csv"
        experiment_result.feature_importance.to_csv(fi_path, index=False, encoding="utf-8")
        artifacts["feature_importance.csv"] = str(fi_path)

    run_json_path = out_dir / "run.json"
    with run_json_path.open("w", encoding="utf-8") as fh:
        json.dump(experiment_result.run_metadata, fh, ensure_ascii=False, indent=2)
    artifacts["run.json"] = str(run_json_path)

    qc_path = out_dir / "quality_report.json"
    qc_payload = (
        quality_report.to_dict()
        if quality_report is not None
        else {
            "status": "warning",
            "note": "گزارش کیفیت مستقل به تابع export_report ارسال نشد.",
            "data_mode": experiment_result.data_mode,
        }
    )
    with qc_path.open("w", encoding="utf-8") as fh:
        json.dump(qc_payload, fh, ensure_ascii=False, indent=2)
    artifacts["quality_report.json"] = str(qc_path)

    meta = experiment_result.run_metadata
    provenance = {
        "run_id": run_id,
        "created_at_utc": meta.get("created_at_utc"),
        "data_mode": experiment_result.data_mode,
        "data_mode_fa": meta.get("data_mode_fa"),
        "evaluation_mode": meta.get("evaluation_mode"),
        "evaluation_scenario": meta.get("evaluation_scenario"),
        "evaluation_split_mode": meta.get("evaluation_split_mode"),
        "n_folds": meta.get("n_folds"),
        "explainability": meta.get("explainability", {}),
        "software_version": meta.get("software_version"),
        "model_engine_version": meta.get("model_engine_version"),
        "feature_engine_version": meta.get("feature_engine_version"),
        "adapter_name": meta.get("adapter_name"),
        "adapter_version": meta.get("adapter_version"),
        "config_hash": meta.get("config_hash"),
        "source_hashes": meta.get("source_hashes", {}),
        "seed": meta.get("config", {}).get("seed"),
        "environment": meta.get("environment", {}),
    }
    prov_path = out_dir / "provenance.json"
    with prov_path.open("w", encoding="utf-8") as fh:
        json.dump(provenance, fh, ensure_ascii=False, indent=2)
    artifacts["provenance.json"] = str(prov_path)

    fdict_path = out_dir / "feature_dictionary.json"
    fdict_payload = feature_set.feature_dictionary if feature_set is not None else []
    with fdict_path.open("w", encoding="utf-8") as fh:
        json.dump(fdict_payload, fh, ensure_ascii=False, indent=2)
    artifacts["feature_dictionary.json"] = str(fdict_path)

    if experiment_result.split_assignments is not None:
        if export_config.include_parquet:
            try:
                split_path = out_dir / "split_assignments.parquet"
                experiment_result.split_assignments.to_parquet(split_path, index=False)
                artifacts["split_assignments.parquet"] = str(split_path)
            except Exception as exc:
                warnings.append(
                    f"ذخیرهٔ Parquet با خطا مواجه شد و نسخهٔ CSV جایگزین شد: {exc}"
                )
                split_csv_path = out_dir / "split_assignments.csv"
                experiment_result.split_assignments.to_csv(
                    split_csv_path, index=False, encoding="utf-8"
                )
                artifacts["split_assignments.csv"] = str(split_csv_path)
        else:
            split_csv_path = out_dir / "split_assignments.csv"
            experiment_result.split_assignments.to_csv(
                split_csv_path, index=False, encoding="utf-8"
            )
            artifacts["split_assignments.csv"] = str(split_csv_path)

    report_path = out_dir / "REPORT_FA.md"
    report_md = _generate_persian_report(experiment_result, quality_report)
    report_path.write_text(report_md, encoding="utf-8")
    artifacts["REPORT_FA.md"] = str(report_path)

    status = "warning" if warnings else "ok"
    return ArtifactManifest(
        status=status,
        warnings=warnings,
        errors=errors,
        run_id=run_id,
        output_dir=str(out_dir),
        artifacts=artifacts,
        data_mode=experiment_result.data_mode,
    )
