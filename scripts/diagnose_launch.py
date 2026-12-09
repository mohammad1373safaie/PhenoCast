"""
PhenoStress isolated launch diagnostics (Section 18).
Checks each critical library in a SEPARATE subprocess with Python faulthandler enabled,
captures stdout/stderr/return codes (including negative Windows crash codes),
and writes a complete UTF-8 report to PhenoStress_startup.log.
"""
from __future__ import annotations

import argparse
import os
import platform
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# تنظیم اجباری یونیکد برای جلوگیری از خطاهای زبان فارسی در ترمینال ویندوز
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

REQUIRED_CORE_MODULES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "pyarrow",
    "phenostress.services.experiment_service",
)

OPTIONAL_UI_MODULES: tuple[str, ...] = (
    "PySide6",
)

def _probe_module_isolated(module_name: str, timeout_sec: int = 30) -> dict[str, object]:
    probe_code = (
        "import faulthandler, importlib, sys; "
        "faulthandler.enable(file=sys.stderr, all_threads=True); "
        f"mod = importlib.import_module({module_name!r}); "
        "ver = getattr(mod, '__version__', 'N/A'); "
        "path = getattr(mod, '__file__', 'built-in'); "
        "print(f'VERSION={{ver}} | FILE={{path}}')"
    )
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONFAULTHANDLER"] = "1"

    try:
        proc = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-c", probe_code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            env=env,
        )
        return {
            "module": module_name,
            "returncode": proc.returncode,
            "ok": proc.returncode == 0,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "module": module_name,
            "returncode": -999,
            "ok": False,
            "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
            "stderr": f"TIMEOUT after {timeout_sec}s while importing {module_name}",
        }
    except Exception as exc:
        return {
            "module": module_name,
            "returncode": -998,
            "ok": False,
            "stdout": "",
            "stderr": f"Unexpected subprocess launcher error: {exc}",
        }

def run_diagnostics(
    log_path: Path,
    require_ui: bool = False,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    modules_to_test = list(REQUIRED_CORE_MODULES) + list(OPTIONAL_UI_MODULES)

    header_lines = [
        "=" * 76,
        "PhenoStress Startup Diagnostics Log (Section 18)",
        f"Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"OS / Platform  : {platform.platform()}",
        f"Python Version : {platform.python_version()}",
        f"Python Arch    : {struct.calcsize('P') * 8}-bit ({platform.machine()})",
        f"Executable     : {sys.executable}",
        f"Working Dir    : {Path.cwd()}",
        f"Log File       : {log_path.resolve()}",
        "=" * 76,
        "",
    ]

    results: list[dict[str, object]] = []
    for mod_name in modules_to_test:
        results.append(_probe_module_isolated(mod_name))

    body_lines: list[str] = []
    core_failed: list[str] = []
    ui_failed: list[str] = []

    for r in results:
        mod_name = str(r["module"])
        status_tag = "OK" if r["ok"] else "FAILED"
        body_lines.append(f"[{status_tag}] {mod_name} | exit_code={r['returncode']}")
        if r["stdout"]:
            body_lines.append(f"  stdout: {r['stdout']}")
        if r["stderr"]:
            body_lines.append(f"  stderr: {r['stderr']}")
        body_lines.append("")

        if not r["ok"]:
            if mod_name in REQUIRED_CORE_MODULES:
                core_failed.append(mod_name)
            else:
                ui_failed.append(mod_name)

    overall_failed = bool(core_failed) or (require_ui and bool(ui_failed))
    summary_lines = [
        "-" * 76,
        f"Core modules failed    : {core_failed if core_failed else 'None'}",
        f"Optional UI failed     : {ui_failed if ui_failed else 'None'}",
        f"Overall diagnostic exit: {'FAIL (1)' if overall_failed else 'PASS (0)'}",
        "-" * 76,
    ]

    full_text = "\n".join(header_lines + body_lines + summary_lines) + "\n"
    log_path.write_text(full_text, encoding="utf-8")

    if overall_failed:
        print(
            f"[خطای راه‌اندازی] بررسی ایزولهٔ کتابخانه‌ها ناموفق بود. جزئیات در '{log_path}' ثبت شد.",
            file=sys.stderr,
        )
        return 1

    print(f"[موفق] بررسی ایزولهٔ کتابخانه‌های PhenoStress با موفقیت انجام شد. گزارش: {log_path}")
    if ui_failed:
        print(
            f"[هشدار] کتابخانهٔ دسکتاپ ({ui_failed}) در این محیط نصب/آماده نیست، اما موتور تحلیلی هسته آماده است."
        )
    return 0

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PhenoStress isolated startup diagnostics")
    parser.add_argument(
        "--log",
        type=str,
        default="PhenoStress_startup.log",
        help="مسیر فایل ثبت گزارش راه‌اندازی",
    )
    parser.add_argument(
        "--require-ui",
        action="store_true",
        help="در صورت نبود PySide6 نیز کد خروج شکست بازگردانده شود",
    )
    args = parser.parse_args(argv)
    return run_diagnostics(log_path=Path(args.log), require_ui=args.require_ui)

if __name__ == "__main__":
    raise SystemExit(main())