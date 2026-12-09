from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import Qt, Signal, QUrl
from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from phenostress.contracts.models import (
    ArtifactManifest,
    EvaluationConfig,
    ExperimentResult,
    QualityReport,
    StudyConfig,
)
from phenostress.modeling.runner import ALL_REFERENCE_MODELS
from phenostress.ui.design_tokens import TYPOGRAPHY, build_app_stylesheet, normalize_theme
from phenostress.ui.i18n import normalize_lang, tr
from phenostress.ui.user_prefs import UserPrefs, load_user_prefs, save_user_prefs
from phenostress.ui.research_tabs import (
    HybridBenchmarkTab,
    KinematicsTab,
    ResearchInterpretationTab,
    SignalDetectionTab,
    SequenceBenchmarkTab,
    wrap_tab_in_scroll_area,
)
from phenostress.ui.workers import AnalysisJobSpec, ExperimentWorker
from phenostress.version import SOFTWARE_VERSION


class FileDropLineEdit(QLineEdit):
    """LTR path input field supporting OS file Drag & Drop (Section 15 & Phase 5)."""

    def __init__(
        self,
        allowed_suffixes: tuple[str, ...] = (".csv",),
        placeholder: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.allowed_suffixes = tuple(s.lower() for s in allowed_suffixes)
        self.setAcceptDrops(True)
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.setPlaceholderText(placeholder)

    def _extract_valid_path(self, event: QDragEnterEvent | QDropEvent) -> str | None:
        mime = event.mimeData()
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            if url.isLocalFile():
                local_path = url.toLocalFile()
                if (
                    not self.allowed_suffixes
                    or Path(local_path).suffix.lower() in self.allowed_suffixes
                ):
                    return local_path
        return None

    def _set_hover_style(self, active: bool) -> None:
        self.setProperty("dragHover", "true" if active else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._extract_valid_path(event) is not None:
            self._set_hover_style(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: Any) -> None:
        self._set_hover_style(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_hover_style(False)
        path = self._extract_valid_path(event)
        if path is not None:
            self.setText(path)
            event.acceptProposedAction()
        else:
            event.ignore()


class FileDropRow(QWidget):
    """Composite row: Persian label + Drag & Drop path input + Browse + Clear buttons."""

    def __init__(
        self,
        label_fa: str,
        file_filter: str,
        allowed_suffixes: tuple[str, ...],
        placeholder: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.file_filter = file_filter
        self.setAcceptDrops(True)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(8)

        self.label = QLabel(label_fa, self)
        self.label.setMinimumWidth(170)
        self.path_edit = FileDropLineEdit(
            allowed_suffixes=allowed_suffixes,
            placeholder=placeholder,
            parent=self,
        )
        self.browse_btn = QPushButton("انتخاب فایل...", self)
        self.clear_btn = QPushButton("پاک‌کردن", self)

        self.browse_btn.clicked.connect(self._on_browse)
        self.clear_btn.clicked.connect(self.path_edit.clear)

        layout.addWidget(self.label)
        layout.addWidget(self.path_edit, stretch=1)
        layout.addWidget(self.browse_btn)
        layout.addWidget(self.clear_btn)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self.path_edit.isEnabled() and self.path_edit._extract_valid_path(event) is not None:
            self.path_edit._set_hover_style(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: Any) -> None:
        self.path_edit._set_hover_style(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.path_edit._set_hover_style(False)
        if self.path_edit.isEnabled():
            path = self.path_edit._extract_valid_path(event)
            if path is not None:
                self.path_edit.setText(path)
                event.acceptProposedAction()
                return
        event.ignore()

    def _on_browse(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            f"انتخاب {self.label.text()}",
            str(Path.cwd()),
            self.file_filter,
        )
        if selected:
            self.path_edit.setText(selected)

    def path(self) -> str:
        return self.path_edit.text().strip()

    def set_path(self, value: str) -> None:
        self.path_edit.setText(value)

    def set_controls_enabled(self, enabled: bool) -> None:
        self.path_edit.setEnabled(enabled)
        self.browse_btn.setEnabled(enabled)
        self.clear_btn.setEnabled(enabled)

    def set_texts(self, label_text: str, placeholder: str, browse_text: str, clear_text: str) -> None:
        self.label.setText(label_text)
        self.path_edit.setPlaceholderText(placeholder)
        self.browse_btn.setText(browse_text)
        self.clear_btn.setText(clear_text)



class WorkflowStepperBar(QWidget):
    """Guided 5-stage horizontal research workflow stepper (click to jump, live completion badges)."""

    stage_clicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lang = "fa"
        self._completed: set[int] = set()
        self._active_stage: int = 0
        self._buttons: list[QPushButton] = []
        self._arrows: list[QLabel] = []

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(6)

        for idx in range(5):
            btn = QPushButton(self)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setMinimumHeight(32)
            btn.clicked.connect(lambda _checked=False, s=idx: self.stage_clicked.emit(s))
            self._buttons.append(btn)
            layout.addWidget(btn, stretch=1)
            if idx < 4:
                arr = QLabel("←", self)
                arr.setAlignment(Qt.AlignmentFlag.AlignCenter)
                arr.setStyleSheet("font-weight: bold; padding: 0 2px;")
                self._arrows.append(arr)
                layout.addWidget(arr)

        self.set_language("fa")

    def set_language(self, lang: str) -> None:
        self._lang = normalize_lang(lang)
        self.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft if self._lang == "fa" else Qt.LayoutDirection.LeftToRight
        )
        arrow_char = "←" if self._lang == "fa" else "→"
        for arr in self._arrows:
            arr.setText(arrow_char)
        self._refresh()

    def set_active_stage(self, stage_idx: int) -> None:
        self._active_stage = max(0, min(4, int(stage_idx)))
        self._refresh()

    def mark_completed(self, stage_idx: int) -> None:
        if 0 <= stage_idx <= 4:
            self._completed.add(stage_idx)
            self._refresh()

    @property
    def completed_stages(self) -> set[int]:
        return set(self._completed)

    def _refresh(self) -> None:
        for idx, btn in enumerate(self._buttons):
            base = tr(self._lang, f"flow_s{idx + 1}")
            done = idx in self._completed
            active = idx == self._active_stage
            btn.setText(f"✓ {base}" if done else base)
            if active:
                btn.setStyleSheet(
                    "QPushButton { background-color: #0284C7; color: #FFFFFF; border: 1.5px solid #38BDF8; border-radius: 14px; padding: 4px 10px; font-weight: bold; }"
                )
            elif done:
                btn.setStyleSheet(
                    "QPushButton { background-color: #059669; color: #FFFFFF; border: 1px solid #10B981; border-radius: 14px; padding: 4px 10px; font-weight: bold; }"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { border-radius: 14px; padding: 4px 10px; font-weight: bold; }"
                )


class MainWindow(QMainWindow):
    """
    PhenoCast Desktop Main Window (PySide6, Persian RTL — 6-Tab Research Suite).
      - Tab 1: Core Experiment, Temporal Splits & Exact SHAP (Phases 1-5)
      - Tab 2: Longitudinal Kinematics, Personal Baselines & 300-DPI Plots (Phase 7)
      - Tab 3: 4-Stage Incremental Validity, Weighted Geometric Hybrid Gate & Ablation (Phase 8)
      - Tab 4: Deep Sequence Models — PyTorch LSTM & Compact Temporal Transformer (Phase 11)
      - Tab 5: Persian Research Interpretation, SHAP Biomarkers & Chapter 4 Ready Report
    """

    def __init__(
        self,
        workspace_dir: str | Path = "workspace",
        initial_theme: str | None = None,
        initial_language: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.workspace_dir = Path(workspace_dir)
        self._prefs_ready = False
        saved_prefs = load_user_prefs(self.workspace_dir)
        self._theme = normalize_theme(initial_theme) if initial_theme is not None else saved_prefs.theme
        self._lang = normalize_lang(initial_language) if initial_language is not None else saved_prefs.language
        self._last_daily_csv = saved_prefs.last_daily_csv
        self._last_output_dir = saved_prefs.last_output_dir
        self._last_predictions_csv = saved_prefs.last_predictions_csv
        self._worker: ExperimentWorker | None = None
        self._last_manifest: ArtifactManifest | None = None
        self._has_displayed_results = False

        self.setWindowTitle(
            f"PhenoCast v{SOFTWARE_VERSION} — نرم‌افزار پژوهشی پیش‌بینی استرس تحصیلی"
        )
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.setFont(QFont("B Nazanin", 13))
        self.resize(1220, 900)

        self._build_ui()
        self._connect_signals()
        self._load_stylesheet()
        self._apply_theme(self._theme)
        self.set_language(self._lang)
        self._sync_mode_controls()
        self._restore_session_paths()
        self._prefs_ready = True

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        outer_layout = QVBoxLayout(central)
        outer_layout.setContentsMargins(14, 12, 14, 12)
        outer_layout.setSpacing(10)

        # --- Top Header Bar (Shared across all tabs) ---
        header_row = QHBoxLayout()
        self.header_title_lbl = QLabel(
            "پژوهش فنوتیپ‌یابی دیجیتال PhenoCast (اجرای محلی آفلاین روی CPU)", self
        )
        self.header_title_lbl.setStyleSheet("font-size: 12.5pt; font-weight: bold;")

        self.lang_toggle_btn = QPushButton("🌐 English", self)
        self.lang_toggle_btn.setObjectName("langToggleBtn")
        self.lang_toggle_btn.setToolTip(tr(self._lang, "lang_switch_tooltip"))
        self.lang_toggle_btn.setStyleSheet(
            "QPushButton { background-color: #2563EB; color: white; font-weight: bold; border-radius: 6px; padding: 5px 12px; }"
            "QPushButton:hover { background-color: #1D4ED8; }"
        )
        self.theme_toggle_btn = QPushButton("تغییر به تم روشن", self)
        self.future_module_btn = QPushButton("تحلیل بقا و ناهنجاری (در دست توسعه)", self)
        self.future_module_btn.setEnabled(False)
        self.future_module_btn.setToolTip(
            "این ماژول در فازهای بعدی پیاده‌سازی خواهد شد؛ هیچ نمودار ساختگی نمایش داده نمی‌شود."
        )

        header_row.addWidget(self.header_title_lbl, stretch=1)
        header_row.addWidget(self.future_module_btn)
        header_row.addWidget(self.lang_toggle_btn)
        header_row.addWidget(self.theme_toggle_btn)
        outer_layout.addLayout(header_row)

        # --- Guided 5-Stage Research User Flow Stepper ---
        self.workflow_stepper = WorkflowStepperBar(self)
        outer_layout.addWidget(self.workflow_stepper)

        # --- Main 6-Tab Container ---
        self.main_tabs = QTabWidget(self)
        outer_layout.addWidget(self.main_tabs, stretch=1)

        # === TAB 1: Core Experiment & SHAP (Exact Phase 5 layout preserved) ===
        core_tab = QWidget(self)
        root_layout = QVBoxLayout(core_tab)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(10)

        self.mode_banner = QLabel(core_tab)
        self.mode_banner.setObjectName("syntheticBanner")
        root_layout.addWidget(self.mode_banner)

        self.stale_banner = QLabel(
            "هشدار (UI01): ورودی یا تنظیمات پس از آخرین اجرا تغییر کرده است؛ "
            "نتایج نمایش‌داده‌شده مربوط به اجرای قبلی هستند و به تنظیمات جدید نسبت داده نمی‌شوند.",
            core_tab,
        )
        self.stale_banner.setObjectName("staleBanner")
        self.stale_banner.setVisible(False)
        root_layout.addWidget(self.stale_banner)

        self.input_group = QGroupBox(
            "۱. ورودی داده‌ها (پشتیبانی از کشیدن و رها کردن فایل / Drag & Drop)", core_tab
        )
        input_layout = QVBoxLayout(self.input_group)
        input_layout.setSpacing(8)

        mode_row = QHBoxLayout()
        self.synthetic_radio = QRadioButton(
            "حالت داده‌ی مصنوعی (برچسب صریح synthetic / مصنوعی)", self.input_group
        )
        self.real_files_radio = QRadioButton(
            "ورود فایل‌های واقعی (CSV حسگر، EMA و دیکشنری)", self.input_group
        )
        self.synthetic_radio.setChecked(True)

        self.synthetic_scenario_combo = QComboBox(self.input_group)
        self.synthetic_scenario_combo.addItem("سناریوی کوچک (small — ۱۲ نفر، ۶۰ روز)", "small")
        self.synthetic_scenario_combo.addItem("سناریوی متوسط (medium — ۴۰ نفر، ۹۰ روز)", "medium")
        self.synthetic_scenario_combo.addItem("سناریوی بزرگ (large — ۱۲۰ نفر، ۱۲۰ روز)", "large")

        mode_row.addWidget(self.synthetic_radio)
        mode_row.addWidget(self.synthetic_scenario_combo)
        mode_row.addSpacing(18)
        mode_row.addWidget(self.real_files_radio)
        mode_row.addStretch(1)
        input_layout.addLayout(mode_row)

        self.sensor_row = FileDropRow(
            label_fa="فایل حسگر روزانه (Sensor CSV):",
            file_filter="CSV Files (*.csv);;All Files (*)",
            allowed_suffixes=(".csv",),
            placeholder="مسیر فایل CSV حسگر (یا فایل یکپارچه روزانه) را انتخاب یا Drag & Drop کنید...",
            parent=self.input_group,
        )
        self.ema_row = FileDropRow(
            label_fa="فایل پاسخ‌های استرس (EMA CSV):",
            file_filter="CSV Files (*.csv);;All Files (*)",
            allowed_suffixes=(".csv",),
            placeholder="مسیر فایل CSV پاسخ‌های EMA (برای اتصال outer join با حسگر)...",
            parent=self.input_group,
        )
        self.dictionary_row = FileDropRow(
            label_fa="فایل فرهنگ داده (Dictionary):",
            file_filter="Data Dictionary (*.csv *.json);;All Files (*)",
            allowed_suffixes=(".csv", ".json"),
            placeholder="اختیاری: مسیر دیکشنری CSV یا feature_dictionary.json را رها کنید...",
            parent=self.input_group,
        )

        input_layout.addWidget(self.sensor_row)
        input_layout.addWidget(self.ema_row)
        input_layout.addWidget(self.dictionary_row)
        root_layout.addWidget(self.input_group)

        self.settings_group = QGroupBox("۲. تنظیمات مدل، ارزیابی زمانی و توضیح‌پذیری SHAP", core_tab)
        settings_grid = QHBoxLayout(self.settings_group)
        settings_grid.setSpacing(20)

        left_form = QFormLayout()
        left_form.setSpacing(8)
        self.base_model_combo = QComboBox(self.settings_group)
        self.base_model_combo.addItem("همه‌ی مدل‌های مرجع + مدل ترکیبی (مقایسه‌ی کامل)", "all_reference")
        self.base_model_combo.addItem("مدل ترکیبی تطبیقی + Ridge جمعیتی", "hybrid_plus_ridge")
        self.base_model_combo.addItem("فقط Ridge جمعیتی (population_ridge)", "population_ridge")
        self.base_model_combo.addItem("فقط جنگل تصادفی (random_forest)", "random_forest")
        self.base_model_combo.addItem("خط مبنای تداوم + میانگین ۷روزه + Ridge", "simple_baselines")

        self.eval_scenario_combo = QComboBox(self.settings_group)
        self.eval_scenario_combo.addItem(
            "پیش‌بینی آینده‌ی افراد شناخته‌شده (known_participant_future)",
            "known_participant_future",
        )
        self.eval_scenario_combo.addItem(
            "تعمیم به دانشجوی جدید (unseen_participant)",
            "unseen_participant",
        )

        self.time_split_combo = QComboBox(self.settings_group)
        self.time_split_combo.addItem(
            "برش زمانی مرجع واحد 60/20/20 (chronological)", "chronological"
        )
        self.time_split_combo.addItem(
            "برش‌های زمانی رو به جلو گسترشی (expanding_forward)", "expanding_forward"
        )
        self.time_split_combo.addItem(
            "برش‌های زمانی رو به جلو لغزان (rolling_forward)", "rolling_forward"
        )

        self.models_lbl = QLabel("مدل‌های اجرایی:", self.settings_group)
        self.scenario_lbl = QLabel("سناریوی تعمیم:", self.settings_group)
        self.split_lbl = QLabel("طرح تقسیم زمانی:", self.settings_group)
        left_form.addRow(self.models_lbl, self.base_model_combo)
        left_form.addRow(self.scenario_lbl, self.eval_scenario_combo)
        left_form.addRow(self.split_lbl, self.time_split_combo)

        right_form = QFormLayout()
        right_form.setSpacing(8)
        self.n_folds_spin = QSpinBox(self.settings_group)
        self.n_folds_spin.setRange(2, 10)
        self.n_folds_spin.setValue(3)

        self.seed_spin = QSpinBox(self.settings_group)
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(7)

        self.shap_checkbox = QCheckBox(
            "فعال‌سازی محاسبه‌ی SHAP و خروجی shap_values.parquet", self.settings_group
        )
        self.shap_checkbox.setChecked(True)

        self.catboost_checkbox = QCheckBox(
            "افزودن مدل اختیاری CatBoost (در صورت نصب بودن)", self.settings_group
        )
        self.catboost_checkbox.setChecked(False)

        self.folds_lbl = QLabel("تعداد برش‌ها (چندبرشی / فرد جدید):", self.settings_group)
        self.seed_lbl = QLabel("عدد بازتولیدپذیری (seed):", self.settings_group)
        right_form.addRow(self.folds_lbl, self.n_folds_spin)
        right_form.addRow(self.seed_lbl, self.seed_spin)
        right_form.addRow("", self.shap_checkbox)
        right_form.addRow("", self.catboost_checkbox)

        settings_grid.addLayout(left_form, stretch=1)
        settings_grid.addLayout(right_form, stretch=1)
        root_layout.addWidget(self.settings_group)

        self.exec_group = QGroupBox(
            "۳. اجرا، گزارش بلادرنگ (Real-time Log) و خلاصه‌ی نتایج آزمون", core_tab
        )
        exec_layout = QVBoxLayout(self.exec_group)
        exec_layout.setSpacing(8)

        action_row = QHBoxLayout()
        self.start_btn = QPushButton("شروع تحلیل", self.exec_group)
        self.start_btn.setObjectName("startAnalysisBtn")
        self.start_btn.setMinimumHeight(44)
        self.start_btn.setStyleSheet(
            "QPushButton { background-color: #059669; color: white; font-weight: bold; border-radius: 6px; padding: 6px 16px; }"
            "QPushButton:hover { background-color: #047857; }"
        )

        self.cancel_btn = QPushButton("توقف امن", self.exec_group)
        self.cancel_btn.setObjectName("cancelAnalysisBtn")
        self.cancel_btn.setEnabled(False)

        self.open_output_btn = QPushButton("باز کردن پوشه‌ی خروجی‌ها", self.exec_group)
        self.open_output_btn.setEnabled(False)

        self.clear_log_btn = QPushButton("پاک‌کردن لاگ", self.exec_group)

        action_row.addWidget(self.start_btn, stretch=2)
        action_row.addWidget(self.cancel_btn)
        action_row.addWidget(self.open_output_btn)
        action_row.addWidget(self.clear_log_btn)
        exec_layout.addLayout(action_row)

        status_row = QHBoxLayout()
        self.stage_label = QLabel("وضعیت: آماده برای شروع تحلیل.", self.exec_group)
        self.progress_bar = QProgressBar(self.exec_group)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("آماده")

        status_row.addWidget(self.stage_label, stretch=2)
        status_row.addWidget(self.progress_bar, stretch=1)
        exec_layout.addLayout(status_row)

        self.log_box = QPlainTextEdit(self.exec_group)
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(180)
        self.log_box.setPlaceholderText(
            "لاگ مراحل واقعی موتور تحلیلی در زمان اجرا در اینجا نمایش داده می‌شود..."
        )
        exec_layout.addWidget(self.log_box, stretch=1)

        self.results_table = QTableWidget(0, 6, self.exec_group)
        self.results_table.setHorizontalHeaderLabels(
            [
                "مدل (model_id)",
                "معیار اصلی MAE فردی",
                "RMSE فردی",
                "MAE کل",
                "پوشش پیش‌بینی",
                "حالت داده",
            ]
        )
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.results_table.setMinimumHeight(220)
        exec_layout.addWidget(self.results_table, stretch=1)

        root_layout.addWidget(self.exec_group, stretch=1)

        self.main_tabs.addTab(
            wrap_tab_in_scroll_area(core_tab, "#FFFFFF"),
            "۱. آزمایش اصلی و SHAP",
        )

        # === TAB 2: Kinematics & Diagnostic Plots (Phase 7) ===
        self.kinematics_tab = KinematicsTab(workspace_dir=self.workspace_dir, parent=self)
        self.main_tabs.addTab(
            wrap_tab_in_scroll_area(self.kinematics_tab, "#F8FAFC"),
            "۲. حرکت‌شناسی و خط پایه (فاز ۷)",
        )

        # === TAB 3: Incremental Validity & Weighted Geometric Hybrid Gate (Phase 8) ===
        self.hybrid_benchmark_tab = HybridBenchmarkTab(workspace_dir=self.workspace_dir, parent=self)
        self.main_tabs.addTab(
            wrap_tab_in_scroll_area(self.hybrid_benchmark_tab, "#F1F5F9"),
            "۳. گیت هندسی–وزنی و Ablation (فاز ۸)",
        )

        # === TAB 4: Deep Sequence Models — LSTM & Transformer (Phase 11) ===
        self.sequence_tab = SequenceBenchmarkTab(workspace_dir=self.workspace_dir, parent=self)
        self.main_tabs.addTab(
            wrap_tab_in_scroll_area(self.sequence_tab, "#E2E8F0"),
            "۴. یادگیری عمیق (LSTM / Transformer)",
        )

        # === TAB 5: Signal Detection Theory (SDT), ROC & FP/FN Reduction (Phase 15) ===
        self.sdt_tab = SignalDetectionTab(workspace_dir=self.workspace_dir, parent=self)
        self.main_tabs.addTab(
            wrap_tab_in_scroll_area(self.sdt_tab, "#D8E2EC"),
            "۵. تحلیل تشخیص سیگنال و خطاهای FP/FN",
        )

        # === TAB 6: Persian Research Interpretation & Chapter 4 Report ===
        self.interpretation_tab = ResearchInterpretationTab(
            workspace_dir=self.workspace_dir, parent=self
        )
        self.main_tabs.addTab(
            wrap_tab_in_scroll_area(self.interpretation_tab, "#CBD5E1"),
            "۶. تفسیر نتایج و گزارش پژوهشی",
        )

    def _connect_signals(self) -> None:
        self.lang_toggle_btn.clicked.connect(self.toggle_language)
        self.theme_toggle_btn.clicked.connect(self.toggle_theme)
        self.synthetic_radio.toggled.connect(self._on_inputs_or_settings_changed)
        self.real_files_radio.toggled.connect(self._on_inputs_or_settings_changed)
        self.synthetic_scenario_combo.currentIndexChanged.connect(
            self._on_inputs_or_settings_changed
        )

        self.sensor_row.path_edit.textChanged.connect(self._on_inputs_or_settings_changed)
        self.ema_row.path_edit.textChanged.connect(self._on_inputs_or_settings_changed)
        self.dictionary_row.path_edit.textChanged.connect(self._on_inputs_or_settings_changed)

        self.base_model_combo.currentIndexChanged.connect(self._on_inputs_or_settings_changed)
        self.eval_scenario_combo.currentIndexChanged.connect(self._on_inputs_or_settings_changed)
        self.time_split_combo.currentIndexChanged.connect(self._on_inputs_or_settings_changed)
        self.n_folds_spin.valueChanged.connect(self._on_inputs_or_settings_changed)
        self.seed_spin.valueChanged.connect(self._on_inputs_or_settings_changed)
        self.shap_checkbox.toggled.connect(self._on_inputs_or_settings_changed)
        self.catboost_checkbox.toggled.connect(self._on_inputs_or_settings_changed)

        self.start_btn.clicked.connect(self.start_analysis)
        self.cancel_btn.clicked.connect(self.cancel_analysis)
        self.open_output_btn.clicked.connect(self._open_last_output_dir)
        self.clear_log_btn.clicked.connect(self.log_box.clear)

        # Guided workflow stepper & cross-tab Auto-Handoff
        self.workflow_stepper.stage_clicked.connect(self._on_stepper_stage_clicked)
        self.main_tabs.currentChanged.connect(self._on_tab_changed)
        self.sensor_row.path_edit.textChanged.connect(self._propagate_daily_csv)
        self.kinematics_tab.csv_picker.path_edit.textChanged.connect(self._propagate_daily_csv)
        self.kinematics_tab.output_ready.connect(self._on_kinematics_output_ready)
        self.hybrid_benchmark_tab.output_ready.connect(self._on_model_output_ready)
        self.sequence_tab.output_ready.connect(self._on_model_output_ready)
        self.sdt_tab.output_ready.connect(self._on_sdt_output_ready)

    def _persist_prefs(self) -> None:
        if getattr(self, "_prefs_ready", False):
            save_user_prefs(
                self.workspace_dir,
                UserPrefs(
                    theme=self._theme,
                    language=self._lang,
                    last_daily_csv=self._last_daily_csv,
                    last_output_dir=self._last_output_dir,
                    last_predictions_csv=self._last_predictions_csv,
                ),
            )

    def _load_stylesheet(self) -> None:
        self.setStyleSheet(build_app_stylesheet(self._theme, self._lang))

    def _apply_theme(self, theme_name: str) -> None:
        self._theme = normalize_theme(theme_name)
        self.setProperty("theme", self._theme)
        if self.centralWidget() is not None:
            self.centralWidget().setProperty("theme", self._theme)
        self.theme_toggle_btn.setText(
            tr(self._lang, "theme_to_light") if self._theme == "dark" else tr(self._lang, "theme_to_dark")
        )
        self._load_stylesheet()
        self.style().unpolish(self)
        self.style().polish(self)
        for child in self.findChildren(QWidget):
            child.style().unpolish(child)
            child.style().polish(child)
        self._persist_prefs()

    def toggle_theme(self) -> None:
        next_theme = "light" if self._theme == "dark" else "dark"
        self._apply_theme(next_theme)

    @property
    def current_language(self) -> str:
        return self._lang

    def toggle_language(self) -> None:
        next_lang = "en" if self._lang == "fa" else "fa"
        self.set_language(next_lang)

    def set_language(self, lang: str) -> None:
        self._lang = normalize_lang(lang)
        direction = Qt.LayoutDirection.RightToLeft if self._lang == "fa" else Qt.LayoutDirection.LeftToRight
        self.setLayoutDirection(direction)
        typo = TYPOGRAPHY[self._lang]
        self.setFont(QFont(str(typo["qt_family"]), int(typo["size_pt"])))

        self.setWindowTitle(tr(self._lang, "window_title", version=SOFTWARE_VERSION))
        self.header_title_lbl.setText(tr(self._lang, "header_title"))
        self.lang_toggle_btn.setText(tr(self._lang, "lang_switch_btn"))
        self.lang_toggle_btn.setToolTip(tr(self._lang, "lang_switch_tooltip"))
        self.future_module_btn.setText(tr(self._lang, "future_module_btn"))
        self.future_module_btn.setToolTip(tr(self._lang, "future_module_tooltip"))
        self.theme_toggle_btn.setText(
            tr(self._lang, "theme_to_light") if self._theme == "dark" else tr(self._lang, "theme_to_dark")
        )

        self.workflow_stepper.set_language(self._lang)

        # Update all 6 tab titles
        for idx, key in enumerate(["tab_1", "tab_2", "tab_3", "tab_4", "tab_5", "tab_6"]):
            if idx < self.main_tabs.count():
                self.main_tabs.setTabText(idx, tr(self._lang, key))

        # Tab 1 strings
        self.stale_banner.setText(tr(self._lang, "stale_banner"))
        self.input_group.setTitle(tr(self._lang, "t1_input_group"))
        self.synthetic_radio.setText(tr(self._lang, "t1_syn_radio"))
        self.real_files_radio.setText(tr(self._lang, "t1_real_radio"))
        for idx, key in enumerate(["t1_syn_small", "t1_syn_medium", "t1_syn_large"]):
            if idx < self.synthetic_scenario_combo.count():
                self.synthetic_scenario_combo.setItemText(idx, tr(self._lang, key))

        browse_txt = tr(self._lang, "browse_file")
        clear_txt = tr(self._lang, "clear")
        self.sensor_row.set_texts(tr(self._lang, "t1_sensor_lbl"), tr(self._lang, "t1_sensor_ph"), browse_txt, clear_txt)
        self.ema_row.set_texts(tr(self._lang, "t1_ema_lbl"), tr(self._lang, "t1_ema_ph"), browse_txt, clear_txt)
        self.dictionary_row.set_texts(tr(self._lang, "t1_dict_lbl"), tr(self._lang, "t1_dict_ph"), browse_txt, clear_txt)

        self.settings_group.setTitle(tr(self._lang, "t1_settings_group"))
        self.models_lbl.setText(tr(self._lang, "t1_models_lbl"))
        self.scenario_lbl.setText(tr(self._lang, "t1_scenario_lbl"))
        self.split_lbl.setText(tr(self._lang, "t1_split_lbl"))
        self.folds_lbl.setText(tr(self._lang, "t1_folds_lbl"))
        self.seed_lbl.setText(tr(self._lang, "t1_seed_lbl"))

        for idx, key in enumerate(["t1_model_all", "t1_model_hybrid_ridge", "t1_model_ridge", "t1_model_rf", "t1_model_simple"]):
            if idx < self.base_model_combo.count():
                self.base_model_combo.setItemText(idx, tr(self._lang, key))
        for idx, key in enumerate(["t1_scen_known", "t1_scen_unseen"]):
            if idx < self.eval_scenario_combo.count():
                self.eval_scenario_combo.setItemText(idx, tr(self._lang, key))
        for idx, key in enumerate(["t1_split_chrono", "t1_split_exp", "t1_split_roll"]):
            if idx < self.time_split_combo.count():
                self.time_split_combo.setItemText(idx, tr(self._lang, key))

        self.shap_checkbox.setText(tr(self._lang, "t1_shap_cb"))
        self.catboost_checkbox.setText(tr(self._lang, "t1_catboost_cb"))
        self.exec_group.setTitle(tr(self._lang, "t1_exec_group"))
        self.start_btn.setText(tr(self._lang, "t1_start_btn"))
        self.cancel_btn.setText(tr(self._lang, "t1_cancel_btn"))
        self.open_output_btn.setText(tr(self._lang, "t1_open_out_btn"))
        self.clear_log_btn.setText(tr(self._lang, "t1_clear_log_btn"))
        if not self._has_displayed_results:
            self.stage_label.setText(tr(self._lang, "t1_stage_ready"))
            self.progress_bar.setFormat(tr(self._lang, "t1_progress_ready"))
        self.log_box.setPlaceholderText(tr(self._lang, "t1_log_ph"))
        self.results_table.setHorizontalHeaderLabels(
            [tr(self._lang, f"t1_tbl_h{i}") for i in range(6)]
        )

        # Delegate to Tabs 2-6
        for tab in (
            self.kinematics_tab,
            self.hybrid_benchmark_tab,
            self.sequence_tab,
            self.sdt_tab,
            self.interpretation_tab,
        ):
            if hasattr(tab, "set_language"):
                tab.set_language(self._lang)

        self._load_stylesheet()
        self._apply_theme(self._theme)
        self._sync_mode_controls()
        self._persist_prefs()

    def _sync_mode_controls(self) -> None:
        use_syn = self.synthetic_radio.isChecked()
        self.synthetic_scenario_combo.setEnabled(use_syn)
        self.sensor_row.set_controls_enabled(not use_syn)
        self.ema_row.set_controls_enabled(not use_syn)
        self.dictionary_row.set_controls_enabled(not use_syn)

        is_unseen = self.eval_scenario_combo.currentData() == "unseen_participant"
        is_multifold = self.time_split_combo.currentData() in (
            "expanding_forward",
            "rolling_forward",
        )
        self.n_folds_spin.setEnabled(is_unseen or is_multifold)
        self.time_split_combo.setEnabled(not is_unseen)

        if use_syn:
            self.mode_banner.setObjectName("syntheticBanner")
            self.mode_banner.setText(tr(self._lang, "mode_syn_banner"))
        else:
            self.mode_banner.setObjectName("realModeBanner")
            self.mode_banner.setText(tr(self._lang, "mode_real_banner"))
        self.mode_banner.style().unpolish(self.mode_banner)
        self.mode_banner.style().polish(self.mode_banner)

    def _on_stepper_stage_clicked(self, stage_idx: int) -> None:
        stage_to_tab = {0: 0, 1: 1, 2: 2, 3: 4, 4: 5}
        target = stage_to_tab.get(stage_idx, 0)
        if target < self.main_tabs.count():
            self.main_tabs.setCurrentIndex(target)
        self.workflow_stepper.set_active_stage(stage_idx)

    def _on_tab_changed(self, tab_idx: int) -> None:
        tab_to_stage = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 4}
        self.workflow_stepper.set_active_stage(tab_to_stage.get(tab_idx, 0))

    @staticmethod
    def _find_predictions_in_dir(out_dir: str | Path) -> str:
        base = Path(out_dir)
        if not base.exists():
            return ""
        for name in ("test_predictions.csv", "predictions.csv"):
            hits = sorted(base.rglob(name), key=lambda p: p.stat().st_mtime, reverse=True)
            if hits:
                return str(hits[0])
        return ""

    def _propagate_daily_csv(self, path_str: str) -> None:
        clean = str(path_str or "").strip()
        if not clean or not clean.lower().endswith(".csv"):
            return
        if clean != self._last_daily_csv:
            self._last_daily_csv = clean
            for picker in (
                self.kinematics_tab.csv_picker,
                self.hybrid_benchmark_tab.csv_picker,
                self.sequence_tab.csv_picker,
            ):
                if picker.path() != clean:
                    picker.path_edit.blockSignals(True)
                    picker.set_path(clean)
                    picker.path_edit.blockSignals(False)
            self._persist_prefs()

    def _on_kinematics_output_ready(self, out_dir: str) -> None:
        self.workflow_stepper.mark_completed(1)
        if out_dir:
            self._last_output_dir = out_dir
            self._persist_prefs()

    def _on_model_output_ready(self, out_dir: str) -> None:
        self.workflow_stepper.mark_completed(2)
        if not out_dir:
            return
        self._last_output_dir = out_dir
        self.interpretation_tab.dir_edit.setText(out_dir)
        pred_file = self._find_predictions_in_dir(out_dir)
        if pred_file:
            self._last_predictions_csv = pred_file
            self.sdt_tab.pred_path_edit.setText(pred_file)
        self._persist_prefs()

    def _on_sdt_output_ready(self, out_dir: str) -> None:
        self.workflow_stepper.mark_completed(3)
        if out_dir:
            self._last_output_dir = out_dir
            self._persist_prefs()

    def _restore_session_paths(self) -> None:
        if self._last_daily_csv and Path(self._last_daily_csv).exists():
            for picker in (
                self.kinematics_tab.csv_picker,
                self.hybrid_benchmark_tab.csv_picker,
                self.sequence_tab.csv_picker,
            ):
                picker.set_path(self._last_daily_csv)
        if self._last_predictions_csv and Path(self._last_predictions_csv).exists():
            self.sdt_tab.pred_path_edit.setText(self._last_predictions_csv)
        if self._last_output_dir and Path(self._last_output_dir).exists():
            self.interpretation_tab.dir_edit.setText(self._last_output_dir)

    def _on_inputs_or_settings_changed(self, *_: Any) -> None:
        self._sync_mode_controls()
        if self._has_displayed_results:
            self.stale_banner.setVisible(True)

    def _resolve_selected_models(self) -> list[str]:
        key = str(self.base_model_combo.currentData())
        if key == "all_reference":
            models = list(ALL_REFERENCE_MODELS)
        elif key == "hybrid_plus_ridge":
            models = ["population_ridge", "fixed_personal_weight", "adaptive_gate_reference"]
        elif key == "population_ridge":
            models = ["population_ridge"]
        elif key == "random_forest":
            models = ["random_forest"]
        elif key == "simple_baselines":
            models = ["persistence", "rolling_mean_7d", "population_ridge"]
        else:
            models = list(ALL_REFERENCE_MODELS)

        if self.catboost_checkbox.isChecked() and "catboost" not in models:
            models.append("catboost")
        return models

    def build_job_spec(self) -> AnalysisJobSpec:
        use_syn = self.synthetic_radio.isChecked()
        scenario = str(self.eval_scenario_combo.currentData())
        split_mode = str(self.time_split_combo.currentData())
        n_folds = int(self.n_folds_spin.value())

        cfg = StudyConfig(
            study_id="desktop_synthetic_demo" if use_syn else "desktop_real_study",
            data_mode="synthetic" if use_syn else "real",
            seed=int(self.seed_spin.value()),
            evaluation=EvaluationConfig(
                scenario=scenario,
                split=split_mode,
                n_temporal_folds=n_folds,
                n_participant_folds=n_folds,
                enable_shap=bool(self.shap_checkbox.isChecked()),
                include_optional_models=bool(self.catboost_checkbox.isChecked()),
            ),
        )
        return AnalysisJobSpec(
            workspace_dir=str(self.workspace_dir),
            study_config=cfg,
            use_synthetic=use_syn,
            synthetic_scenario=str(self.synthetic_scenario_combo.currentData()),
            sensor_csv_path=self.sensor_row.path(),
            ema_csv_path=self.ema_row.path(),
            dictionary_path=self.dictionary_row.path(),
            include_models=self._resolve_selected_models(),
        )

    def _set_running_ui_state(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        self.input_group.setEnabled(not running)
        self.settings_group.setEnabled(not running)

    def start_analysis(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        job = self.build_job_spec()
        if not job.use_synthetic and not job.sensor_csv_path and not job.ema_csv_path:
            QMessageBox.warning(
                self,
                "ورودی ناقص",
                "در حالت داده‌ی واقعی، ابتدا فایل CSV حسگر یا فایل EMA را انتخاب (یا Drag & Drop) کنید.",
            )
            return

        self.stale_banner.setVisible(False)
        self.open_output_btn.setEnabled(False)
        self._set_running_ui_state(True)
        self.stage_label.setText("وضعیت: در حال آماده‌سازی موتور تحلیلی...")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat("در حال اجرا...")

        self._worker = ExperimentWorker(job=job, parent=self)
        self._worker.log_message.connect(self._append_log)
        self._worker.stage_changed.connect(self._on_stage_changed)
        self._worker.progress_changed.connect(self._on_progress_changed)
        self._worker.finished_success.connect(self._on_worker_success)
        self._worker.finished_error.connect(self._on_worker_error)
        self._worker.finished_cancelled.connect(self._on_worker_cancelled)
        self._worker.start()

    def cancel_analysis(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.cancel_btn.setEnabled(False)
            self.stage_label.setText(
                "وضعیت: درخواست توقف امن ثبت شد؛ در انتظار پایان مرحله‌ی جاری..."
            )
            self._worker.requestInterruption()

    def _append_log(self, line: str) -> None:
        self.log_box.appendPlainText(line)

    def _on_stage_changed(self, stage: str, message: str) -> None:
        self.stage_label.setText(f"مرحله [{stage}]: {message}")

    def _on_progress_changed(self, current: int, total: int) -> None:
        if total == 0:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("در حال پردازش...")
        else:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(current)
            self.progress_bar.setFormat("%p%")

    def _populate_results_table(self, exp_res: ExperimentResult) -> None:
        self.results_table.setRowCount(0)
        if exp_res.metrics is None or exp_res.metrics.empty:
            return

        test_df = exp_res.metrics[exp_res.metrics["split"] == "test"].copy()
        if test_df.empty:
            return
        test_df = test_df.sort_values("participant_macro_mae", na_position="last")

        mode_fa = "مصنوعی (synthetic)" if exp_res.data_mode == "synthetic" else "واقعی (real)"
        self.results_table.setRowCount(len(test_df))
        for row_idx, (_, r) in enumerate(test_df.iterrows()):
            cov_text = (
                f"{float(r['coverage_rate']) * 100:.1f}%"
                if pd.notna(r["coverage_rate"])
                else "ناموجود"
            )
            values = [
                str(r["model_id"]),
                (
                    f"{float(r['participant_macro_mae']):.4f}"
                    if pd.notna(r["participant_macro_mae"])
                    else "ناموجود"
                ),
                (
                    f"{float(r['participant_macro_rmse']):.4f}"
                    if pd.notna(r["participant_macro_rmse"])
                    else "ناموجود"
                ),
                (
                    f"{float(r['overall_mae']):.4f}"
                    if pd.notna(r["overall_mae"])
                    else "ناموجود"
                ),
                cov_text,
                mode_fa,
            ]
            for col_idx, val in enumerate(values):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.results_table.setItem(row_idx, col_idx, item)

    def _on_worker_success(
        self,
        exp_res: ExperimentResult,
        _qc: QualityReport | None,
        manifest: ArtifactManifest | None,
    ) -> None:
        self._set_running_ui_state(False)
        self._last_manifest = manifest
        self._has_displayed_results = True
        self.stale_banner.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("تکمیل شد")
        self.stage_label.setText(f"وضعیت: تکمیل موفق | شناسه‌ی اجرا: {exp_res.run_id}")
        self._populate_results_table(exp_res)
        if manifest is not None and manifest.output_dir:
            self.open_output_btn.setEnabled(True)
            self.workflow_stepper.mark_completed(0)
            self._last_output_dir = str(manifest.output_dir)
            self.interpretation_tab.dir_edit.setText(str(manifest.output_dir))
            pred_file = self._find_predictions_in_dir(manifest.output_dir)
            if pred_file:
                self._last_predictions_csv = pred_file
                self.sdt_tab.pred_path_edit.setText(pred_file)
            self._persist_prefs()
            self.interpretation_tab.generate_report()

    def _on_worker_error(self, user_message_fa: str, technical_details: str) -> None:
        self._set_running_ui_state(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("متوقف با خطا")
        self.stage_label.setText("وضعیت: اجرا با خطا متوقف شد (جزئیات در لاگ ثبت شده است).")
        if technical_details:
            self._append_log(f"[جزئیات فنی]\n{technical_details}")

    def _on_worker_cancelled(self, reason_fa: str) -> None:
        self._set_running_ui_state(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("لغو شد")
        self.stage_label.setText(f"وضعیت: {reason_fa}")

    def _open_last_output_dir(self) -> None:
        if self._last_manifest and self._last_manifest.output_dir:
            out_path = Path(self._last_manifest.output_dir).resolve()
            if out_path.exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_path)))

    def closeEvent(self, event: Any) -> None:
        for worker in (
            self._worker,
            self.kinematics_tab._worker,
            self.hybrid_benchmark_tab._worker,
            self.sequence_tab._worker,
        ):
            if worker is not None and worker.isRunning():
                worker.requestInterruption()
                worker.wait(5000)
        super().closeEvent(event)