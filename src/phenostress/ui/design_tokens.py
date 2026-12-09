"""
PhenoCast Design System Tokens (v1.0) — Single Source of Truth.
Centralizes semantic light/dark color palettes, bilingual typography, spacing,
and Qt stylesheet generation so every current and future research tab stays cohesive.
"""
from __future__ import annotations

from dataclasses import dataclass

from phenostress.ui.i18n import normalize_lang


@dataclass(frozen=True)
class LayoutMetrics:
    grid_unit: int = 8
    radius_sm: int = 5
    radius_md: int = 6
    radius_lg: int = 8
    btn_min_height: int = 36
    cta_min_height: int = 44
    spin_min_width: int = 105
    spin_min_height: int = 30


METRICS = LayoutMetrics()

TYPOGRAPHY: dict[str, dict[str, str | int]] = {
    "fa": {
        "qt_family": "B Nazanin",
        "css_family": "'B Nazanin', 'Vazirmatn', Tahoma, sans-serif",
        "size_pt": 13,
        "css_size": "13pt",
    },
    "en": {
        "qt_family": "Segoe UI",
        "css_family": "'Segoe UI', 'Inter', Arial, sans-serif",
        "size_pt": 10,
        "css_size": "10pt",
    },
}

PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0F172A",
        "surface": "#1E293B",
        "surface_alt": "#162033",
        "input_bg": "#0B1220",
        "border": "#334155",
        "border_focus": "#38BDF8",
        "text": "#F8FAFC",
        "text_muted": "#CBD5E1",
        "primary": "#0284C7",
        "primary_hover": "#0369A1",
        "btn_bg": "#334155",
        "btn_hover": "#475569",
        "btn_disabled_bg": "#1E293B",
        "btn_disabled_fg": "#64748B",
        "tab_bg": "#1E293B",
        "tab_sel_bg": "#0284C7",
        "tab_sel_fg": "#FFFFFF",
        "hdr_bg": "#1E293B",
        "hdr_fg": "#E2E8F0",
        "syn_bg": "#451A03",
        "syn_fg": "#FDE68A",
        "syn_bd": "#D97706",
        "real_bg": "#064E3B",
        "real_fg": "#A7F3D0",
        "real_bd": "#10B981",
        "stale_bg": "#7F1D1D",
        "stale_fg": "#FECACA",
        "stale_bd": "#EF4444",
        "group_title": "#7DD3FC",
        "sel_bg": "#0284C7",
        "sel_fg": "#FFFFFF",
    },
    "light": {
        "bg": "#F1F5F9",
        "surface": "#FFFFFF",
        "surface_alt": "#F8FAFC",
        "input_bg": "#FFFFFF",
        "border": "#CBD5E1",
        "border_focus": "#0284C7",
        "text": "#0F172A",
        "text_muted": "#334155",
        "primary": "#1E3A5F",
        "primary_hover": "#172554",
        "btn_bg": "#E2E8F0",
        "btn_hover": "#CBD5E1",
        "btn_disabled_bg": "#F1F5F9",
        "btn_disabled_fg": "#94A3B8",
        "tab_bg": "#E2E8F0",
        "tab_sel_bg": "#1E3A5F",
        "tab_sel_fg": "#FFFFFF",
        "hdr_bg": "#E2E8F0",
        "hdr_fg": "#0F172A",
        "syn_bg": "#FEF3C7",
        "syn_fg": "#78350F",
        "syn_bd": "#D97706",
        "real_bg": "#DCFCE7",
        "real_fg": "#14532D",
        "real_bd": "#16A34A",
        "stale_bg": "#FEE2E2",
        "stale_fg": "#7F1D1D",
        "stale_bd": "#DC2626",
        "group_title": "#1E3A5F",
        "sel_bg": "#1E3A5F",
        "sel_fg": "#FFFFFF",
    },
}


def normalize_theme(theme_name: str | None) -> str:
    return "light" if str(theme_name).lower() == "light" else "dark"


def build_app_stylesheet(theme_name: str = "dark", lang: str = "fa") -> str:
    """Build the complete high-contrast QSS stylesheet from design tokens."""
    t_key = normalize_theme(theme_name)
    l_key = normalize_lang(lang)
    p = PALETTES[t_key]
    typo = TYPOGRAPHY[l_key]
    font_family = typo["css_family"]
    font_size = typo["css_size"]
    m = METRICS

    return f"""
    QMainWindow, QWidget#tabPageWidget, QScrollArea#tabScrollArea, QScrollArea#tabScrollArea > QWidget > QWidget {{
        background-color: {p['bg']};
        color: {p['text']};
        font-family: {font_family};
        font-size: {font_size};
    }}
    QWidget {{
        color: {p['text']};
        font-family: {font_family};
        font-size: {font_size};
    }}
    QTabWidget::pane {{
        background-color: {p['bg']};
        border: 1px solid {p['border']};
        border-radius: {m.radius_md}px;
    }}
    QTabBar::tab {{
        background-color: {p['tab_bg']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-bottom: none;
        border-top-left-radius: {m.radius_md}px;
        border-top-right-radius: {m.radius_md}px;
        padding: 8px 14px;
        margin-right: 3px;
        font-weight: bold;
    }}
    QTabBar::tab:selected {{
        background-color: {p['tab_sel_bg']};
        color: {p['tab_sel_fg']};
    }}
    QTabBar::tab:hover:!selected {{
        background-color: {p['btn_hover']};
    }}
    QGroupBox {{
        background-color: {p['surface']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: {m.radius_lg}px;
        margin-top: 14px;
        padding: 12px 10px 10px 10px;
        font-weight: bold;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 0 6px;
        color: {p['group_title']};
    }}
    QLabel {{
        background-color: transparent;
        color: {p['text']};
    }}
    QCheckBox, QRadioButton {{
        background-color: transparent;
        color: {p['text']};
        spacing: 6px;
    }}
    QPushButton {{
        background-color: {p['btn_bg']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: {m.radius_md}px;
        padding: 6px 12px;
        font-weight: bold;
    }}
    QPushButton:hover {{
        background-color: {p['btn_hover']};
    }}
    QPushButton:disabled {{
        background-color: {p['btn_disabled_bg']};
        color: {p['btn_disabled_fg']};
        border-color: {p['border']};
    }}
    QSpinBox, QDoubleSpinBox {{
        min-width: {m.spin_min_width}px;
        min-height: {m.spin_min_height}px;
    }}
    QLineEdit, QPlainTextEdit, QTextBrowser, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {p['input_bg']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: {m.radius_sm}px;
        padding: 5px 8px;
        selection-background-color: {p['sel_bg']};
        selection-color: {p['sel_fg']};
    }}
    QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border: 1.5px solid {p['border_focus']};
    }}
    QComboBox QAbstractItemView {{
        background-color: {p['surface']};
        color: {p['text']};
        border: 1px solid {p['border']};
        selection-background-color: {p['sel_bg']};
        selection-color: {p['sel_fg']};
    }}
    QTableWidget {{
        background-color: {p['input_bg']};
        alternate-background-color: {p['surface_alt']};
        color: {p['text']};
        gridline-color: {p['border']};
        border: 1px solid {p['border']};
        border-radius: {m.radius_md}px;
        selection-background-color: {p['sel_bg']};
        selection-color: {p['sel_fg']};
    }}
    QHeaderView::section {{
        background-color: {p['hdr_bg']};
        color: {p['hdr_fg']};
        border: 1px solid {p['border']};
        padding: 6px 8px;
        font-weight: bold;
    }}
    QProgressBar {{
        background-color: {p['input_bg']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: {m.radius_sm}px;
        text-align: center;
    }}
    QProgressBar::chunk {{
        background-color: {p['primary']};
        border-radius: 4px;
    }}
    QLabel#syntheticBanner {{
        background-color: {p['syn_bg']};
        color: {p['syn_fg']};
        border: 1px solid {p['syn_bd']};
        border-radius: {m.radius_md}px;
        padding: 7px 10px;
        font-weight: bold;
    }}
    QLabel#realModeBanner {{
        background-color: {p['real_bg']};
        color: {p['real_fg']};
        border: 1px solid {p['real_bd']};
        border-radius: {m.radius_md}px;
        padding: 7px 10px;
        font-weight: bold;
    }}
    QLabel#staleBanner {{
        background-color: {p['stale_bg']};
        color: {p['stale_fg']};
        border: 1px solid {p['stale_bd']};
        border-radius: {m.radius_md}px;
        padding: 7px 10px;
        font-weight: bold;
    }}
    """