"""
Persistent Local User Preferences & Session State for PhenoCast Desktop UI.
Stores selected theme (dark/light), UI language (fa/en), and last active
project paths inside <workspace_dir>/.phenocast_prefs.json with safe fallback.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from phenostress.ui.design_tokens import normalize_theme
from phenostress.ui.i18n import normalize_lang

PREFS_FILENAME = ".phenocast_prefs.json"


@dataclass
class UserPrefs:
    theme: str = "dark"
    language: str = "fa"
    last_daily_csv: str = ""
    last_output_dir: str = ""
    last_predictions_csv: str = ""


def prefs_file_path(workspace_dir: str | Path) -> Path:
    return Path(workspace_dir) / PREFS_FILENAME


def load_user_prefs(workspace_dir: str | Path) -> UserPrefs:
    path = prefs_file_path(workspace_dir)
    if not path.exists():
        return UserPrefs()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return UserPrefs()
        return UserPrefs(
            theme=normalize_theme(raw.get("theme", "dark")),
            language=normalize_lang(raw.get("language", "fa")),
            last_daily_csv=str(raw.get("last_daily_csv", "") or ""),
            last_output_dir=str(raw.get("last_output_dir", "") or ""),
            last_predictions_csv=str(raw.get("last_predictions_csv", "") or ""),
        )
    except Exception:
        return UserPrefs()


def save_user_prefs(workspace_dir: str | Path, prefs: UserPrefs) -> Path | None:
    path = prefs_file_path(workspace_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(
            UserPrefs(
                theme=normalize_theme(prefs.theme),
                language=normalize_lang(prefs.language),
                last_daily_csv=str(prefs.last_daily_csv or ""),
                last_output_dir=str(prefs.last_output_dir or ""),
                last_predictions_csv=str(prefs.last_predictions_csv or ""),
            )
        )
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
    except Exception:
        return None