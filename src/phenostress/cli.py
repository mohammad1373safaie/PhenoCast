from __future__ import annotations

import argparse
import sys
from pathlib import Path

from phenostress.contracts.config import load_study_config
from phenostress.contracts.models import ColumnMapping, StudyConfig
from phenostress.data.validator import save_quality_report
from phenostress.project.dictionary import load_data_dictionary
from phenostress.services.experiment_service import ExperimentService
from phenostress.version import SOFTWARE_VERSION


def _print_progress(stage: str, msg: str) -> None:
    print(f"[{stage}] {msg}", flush=True)


def _print_summary(exp_res, manifest) -> int:
    if exp_res.status == "error":
        print("اجرای آزمایش با خطا متوقف شد:", file=sys.stderr)
        for err in exp_res.errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    label = "مصنوعی (synthetic)" if exp_res.data_mode == "synthetic" else "واقعی (real)"
    ev_sc = exp_res.run_metadata.get("evaluation_scenario", "")
    ev_sp = exp_res.run_metadata.get("evaluation_split_mode", "")
    print(f"\n=== اجرای PhenoStress با موفقیت کامل شد | داده: {label} | طرح: {ev_sc}/{ev_sp} ===")
    print(f"شناسه اجرا (run_id): {exp_res.run_id}")
    if manifest is not None:
        print(f"پوشه خروجی‌ها: {manifest.output_dir}")
        print(f"گزارش فارسی: {manifest.artifacts.get('REPORT_FA.md', '')}")
        if "shap_values.parquet" in manifest.artifacts:
            print(f"خروجی SHAP: {manifest.artifacts['shap_values.parquet']}")
        if "feature_importance.csv" in manifest.artifacts:
            print(f"اهمیت ویژگی‌ها: {manifest.artifacts['feature_importance.csv']}")

    if exp_res.metrics is not None and not exp_res.metrics.empty:
        test_m = exp_res.metrics[exp_res.metrics["split"] == "test"].sort_values(
            "participant_macro_mae", na_position="last"
        )
        print("\nنتایج بخش آزمون (معیار اصلی: participant_macro_mae):")
        for _, row in test_m.iterrows():
            print(
                f"  - {row['model_id']:24s} | macro_MAE={row['participant_macro_mae']:.4f} "
                f"| macro_RMSE={row['participant_macro_rmse']:.4f} "
                f"| coverage={row['coverage_rate'] * 100:.1f}%"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phenostress",
        description="PhenoStress: موتور آفلاین و بازتولیدپذیر پیش‌بینی استرس تحصیلی روز بعد",
    )
    parser.add_argument("--version", action="version", version=f"PhenoStress {SOFTWARE_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    # Phase 2: init-project
    p_init = sub.add_parser(
        "init-project",
        help="ایجاد پروندهٔ پروژهٔ جدید همراه با فرهنگ داده و ثبت تصمیم‌های باز پژوهش",
    )
    p_init.add_argument("--dir", type=str, required=True)
    p_init.add_argument("--name", type=str, required=True)
    p_init.add_argument("--study-id", type=str, required=True)
    p_init.add_argument("--construct", type=str, default="academic_stress_daily")
    p_init.add_argument("--construct-fa", type=str, default="استرس تحصیلی روزانه")
    p_init.add_argument("--data-mode", choices=["synthetic", "real"], default="synthetic")

    # Phase 2: validate
    p_val = sub.add_parser(
        "validate",
        help="ورود و اعتبارسنجی کیفیت داده و تولید quality_report.json",
    )
    p_val.add_argument("--csv", type=str, default=None)
    p_val.add_argument("--ema-csv", type=str, default=None)
    p_val.add_argument("--sensor-csv", type=str, default=None)
    p_val.add_argument("--dictionary", type=str, default=None)
    p_val.add_argument("--out-qc", type=str, default="quality_report.json")
    p_val.add_argument("--data-mode", choices=["synthetic", "real"], default="synthetic")

    # Phase 1, 3, 4: run-synthetic
    p_syn = sub.add_parser(
        "run-synthetic",
        help="اجرای آزمایش بازتولیدپذیر روی دادهٔ مصنوعی همراه با ارزیابی و SHAP",
    )
    p_syn.add_argument("--config", type=str, default=None)
    p_syn.add_argument("--scenario", choices=["small", "medium", "large"], default="small")
    p_syn.add_argument(
        "--eval-scenario",
        choices=["known_participant_future", "unseen_participant"],
        default=None,
    )
    p_syn.add_argument(
        "--split",
        choices=["chronological", "expanding_forward", "rolling_forward"],
        default=None,
    )
    p_syn.add_argument("--n-folds", type=int, default=None)
    p_syn.add_argument("--include-catboost", action="store_true")
    p_syn.add_argument("--no-shap", action="store_true")
    p_syn.add_argument("--workspace", type=str, default="workspace")

    # Phase 1, 3, 4: run
    p_run = sub.add_parser(
        "run",
        help="اجرای آزمایش روی فایل CSV روزانه یا دو فایل EMA و حسگر",
    )
    p_run.add_argument("--config", type=str, required=True)
    p_run.add_argument("--csv", type=str, default=None)
    p_run.add_argument("--ema-csv", type=str, default=None)
    p_run.add_argument("--sensor-csv", type=str, default=None)
    p_run.add_argument("--dictionary", type=str, default=None)
    p_run.add_argument(
        "--eval-scenario",
        choices=["known_participant_future", "unseen_participant"],
        default=None,
    )
    p_run.add_argument(
        "--split",
        choices=["chronological", "expanding_forward", "rolling_forward"],
        default=None,
    )
    p_run.add_argument("--n-folds", type=int, default=None)
    p_run.add_argument("--include-catboost", action="store_true")
    p_run.add_argument("--no-shap", action="store_true")
    p_run.add_argument("--workspace", type=str, default="workspace")
    p_run.add_argument("--id-col", type=str, default="participant_id")
    p_run.add_argument("--date-col", type=str, default="date")
    p_run.add_argument("--stress-col", type=str, default="stress")
    p_run.add_argument("--coverage-col", type=str, default="quality_coverage")

    return parser


def _apply_eval_overrides(cfg: StudyConfig, args: argparse.Namespace) -> StudyConfig:
    if getattr(args, "eval_scenario", None):
        cfg.evaluation.scenario = args.eval_scenario
    if getattr(args, "split", None):
        cfg.evaluation.split = args.split
    if getattr(args, "n_folds", None) is not None:
        if cfg.evaluation.scenario == "unseen_participant":
            cfg.evaluation.n_participant_folds = int(args.n_folds)
        else:
            cfg.evaluation.n_temporal_folds = int(args.n_folds)
    if getattr(args, "include_catboost", False):
        cfg.evaluation.include_optional_models = True
    if getattr(args, "no_shap", False):
        cfg.evaluation.enable_shap = False
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "init-project":
        service = ExperimentService(workspace_dir=args.dir)
        pm, spec = service.create_project(
            project_dir=args.dir,
            project_name=args.name,
            study_id=args.study_id,
            construct_type=args.construct,
            construct_label_fa=args.construct_fa,
            data_mode=args.data_mode,
        )
        print(f"پروژه با موفقیت ایجاد شد: {pm.project_dir}")
        print(f"  شناسهٔ پروژه: {spec.project_id}")
        print(f"  سازهٔ ثبت‌شده: {spec.construct_type} ({spec.construct_label_fa})")
        print(f"  فرهنگ داده: {pm.dictionary_path}")
        print(f"  تصمیم‌های باز (TO_BE_DEFINED): {len(spec.unresolved_decisions())} مورد")
        return 0

    if args.command == "validate":
        cfg = StudyConfig(data_mode=args.data_mode)
        service = ExperimentService()
        if args.csv:
            source: str | Path | dict[str, str | Path] = Path(args.csv)
        elif args.ema_csv and args.sensor_csv:
            source = {"ema": Path(args.ema_csv), "sensor": Path(args.sensor_csv)}
        else:
            print(
                "خطا: باید یا --csv یا هر دو گزینهٔ --ema-csv و --sensor-csv را مشخص کنید.",
                file=sys.stderr,
            )
            return 2

        imp = service.import_dataset(source=source, mapping=ColumnMapping(), study_config=cfg)
        if imp.status == "error" or imp.dataset is None:
            print("ورود داده با خطا متوقف شد:", file=sys.stderr)
            for err in imp.errors:
                print(f"  - {err}", file=sys.stderr)
            return 1

        data_dict = load_data_dictionary(args.dictionary) if args.dictionary else None
        qc = service.validate_dataset(
            dataset=imp.dataset, study_config=cfg, data_dictionary=data_dict
        )
        out_path = save_quality_report(qc, args.out_qc)
        print(f"گزارش کیفیت در '{out_path}' ذخیره شد | وضعیت: {qc.status} | معتبر: {qc.is_valid}")
        if qc.errors:
            print("خطاهای قطعی:", file=sys.stderr)
            for err in qc.errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        if qc.warnings:
            print("هشدارها:")
            for w in qc.warnings:
                print(f"  - {w}")
        return 0

    service = ExperimentService(workspace_dir=args.workspace)

    if args.command == "run-synthetic":
        cfg = (
            load_study_config(args.config)
            if args.config is not None
            else StudyConfig(data_mode="synthetic")
        )
        cfg = _apply_eval_overrides(cfg, args)
        exp_res, _, manifest = service.run_synthetic_demo(
            study_config=cfg,
            scenario=args.scenario,
            progress_callback=_print_progress,
        )
        return _print_summary(exp_res, manifest)

    if args.command == "run":
        cfg = _apply_eval_overrides(load_study_config(args.config), args)
        data_dict = load_data_dictionary(args.dictionary) if args.dictionary else None
        mapping = ColumnMapping(
            participant_id=args.id_col,
            date=args.date_col,
            stress=args.stress_col,
            quality_coverage=args.coverage_col,
        )
        if args.csv:
            source = Path(args.csv)
        elif args.ema_csv and args.sensor_csv:
            source = {"ema": Path(args.ema_csv), "sensor": Path(args.sensor_csv)}
        else:
            print(
                "خطا: باید یا --csv یا هر دو گزینهٔ --ema-csv و --sensor-csv را مشخص کنید.",
                file=sys.stderr,
            )
            return 2

        exp_res, _, manifest = service.execute_pipeline(
            source=source,
            study_config=cfg,
            mapping=mapping,
            data_dictionary=data_dict,
            progress_callback=_print_progress,
        )
        return _print_summary(exp_res, manifest)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
