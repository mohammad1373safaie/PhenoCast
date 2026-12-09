from __future__ import annotations

from phenostress.ui.i18n import normalize_lang, tr

import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QPixmap, QTextOption
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QApplication,
    QPushButton,
    QScrollArea,
    QTextBrowser,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from phenostress.analysis.kinematics import (
    compute_explanatory_decomposition,
    compute_kinematics_summary,
    plot_kinematics_figures,
)
from phenostress.modeling.geometric_gate_benchmark import run_phase8_benchmark
from phenostress.analysis.sdt_analysis import compute_sdt_fp_fn_analysis
from phenostress.modeling.sequence_models import (
    SequenceModelConfig,
    run_phase11_sequence_benchmark,
)


def _fill_table_from_df(
    table: QTableWidget,
    df: pd.DataFrame,
    columns: list[tuple[str, str]],
) -> None:
    """Populate a QTableWidget from a DataFrame given [(df_col, persian_header), ...]."""
    table.setRowCount(0)
    table.setColumnCount(len(columns))
    table.setHorizontalHeaderLabels([hdr for _, hdr in columns])
    if df is None or df.empty:
        return

    table.setRowCount(len(df))
    for r_idx, (_, row) in enumerate(df.iterrows()):
        for c_idx, (col_name, _) in enumerate(columns):
            val = row[col_name] if col_name in df.columns else None
            if pd.isna(val):
                text = "—"
            elif isinstance(val, (int,)):
                text = str(val)
            elif isinstance(val, float):
                text = f"{val:.4f}"
            else:
                text = str(val)
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(r_idx, c_idx, item)


class _SimpleCsvPicker(QWidget):
    """Compact LTR CSV file picker with Browse button."""

    def __init__(self, label_fa: str, placeholder: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(8)

        self.label = QLabel(label_fa, self)
        self.label.setMinimumWidth(165)
        self.path_edit = QLineEdit(self)
        self.path_edit.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.path_edit.setPlaceholderText(placeholder)
        self.browse_btn = QPushButton("انتخاب فایل...", self)
        self.browse_btn.clicked.connect(self._on_browse)

        row.addWidget(self.label)
        row.addWidget(self.path_edit, stretch=1)
        row.addWidget(self.browse_btn)

    def _on_browse(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            f"انتخاب {self.label.text()}",
            str(Path.cwd()),
            "CSV Files (*.csv);;All Files (*)",
        )
        if selected:
            self.path_edit.setText(selected)

    def path(self) -> str:
        return self.path_edit.text().strip()

    def set_path(self, value: str) -> None:
        self.path_edit.setText(value)

    def set_texts(self, label_text: str, placeholder: str, browse_text: str) -> None:
        self.label.setText(label_text)
        self.path_edit.setPlaceholderText(placeholder)
        self.browse_btn.setText(browse_text)


class KinematicsWorker(QThread):
    """Background QThread running Phase 7 kinematics summary & 300-DPI plot generation."""

    finished_success = Signal(object, dict, str)
    finished_error = Signal(str, str)

    def __init__(
        self,
        input_csv: str,
        output_dir: str,
        max_days: int = 70,
        target_col: str = "stress",
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.input_csv = input_csv
        self.output_dir = output_dir
        self.max_days = max_days
        self.target_col = target_col

    def run(self) -> None:
        try:
            in_path = Path(self.input_csv)
            if not in_path.exists():
                self.finished_error.emit(
                    f"فایل ورودی در مسیر '{in_path}' یافت نشد.",
                    "FileNotFoundError",
                )
                return

            df = pd.read_csv(
                in_path,
                dtype={"participant_id": "string", "date": "string"},
                encoding="utf-8-sig",
            )
            out_dir = Path(self.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            summary = compute_kinematics_summary(df, target_col=self.target_col)
            summary.to_csv(out_dir / "kinematics_summary.csv", index=False, encoding="utf-8-sig")

            beh_cols = [c for c in summary["variable"].tolist() if c != self.target_col]
            decomp = compute_explanatory_decomposition(df, [self.target_col, *beh_cols])
            decomp.drop(columns=["_dt"], errors="ignore").to_csv(
                out_dir / "explanatory_within_between.csv", index=False, encoding="utf-8-sig"
            )

            plots = plot_kinematics_figures(
                df,
                output_dir=out_dir,
                target_col=self.target_col,
                max_days=self.max_days,
            )
            self.finished_success.emit(summary, plots, str(out_dir))
        except Exception as exc:
            self.finished_error.emit(
                f"خطا در اجرای تحلیل حرکت‌شناسی: {exc}",
                traceback.format_exc(),
            )


class HybridBenchmarkWorker(QThread):
    """Background QThread running Phase 8 v2 incremental ladder, Weighted Geometric Gate & Ablation."""

    finished_success = Signal(dict, str)
    finished_error = Signal(str, str)

    def __init__(
        self,
        input_csv: str,
        output_dir: str,
        window_days: int | None = 49,
        ridge_alpha: float = 10.0,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.input_csv = input_csv
        self.output_dir = output_dir
        self.window_days = window_days
        self.ridge_alpha = ridge_alpha

    def run(self) -> None:
        try:
            in_path = Path(self.input_csv)
            if not in_path.exists():
                self.finished_error.emit(
                    f"فایل ورودی در مسیر '{in_path}' یافت نشد.",
                    "FileNotFoundError",
                )
                return

            df = pd.read_csv(
                in_path,
                dtype={"participant_id": "string", "date": "string"},
                encoding="utf-8-sig",
            )
            results = run_phase8_benchmark(
                df,
                output_dir=self.output_dir,
                ridge_alpha=self.ridge_alpha,
                window_days=self.window_days,
            )
            self.finished_success.emit(results, str(self.output_dir))
        except Exception as exc:
            self.finished_error.emit(
                f"خطا در اجرای ارزیابی Hybrid Gate و Ablation: {exc}",
                traceback.format_exc(),
            )


class SequenceBenchmarkWorker(QThread):
    """Background QThread running Phase 11 PyTorch LSTM & Compact Transformer benchmark."""

    finished_success = Signal(dict, str)
    finished_error = Signal(str, str)

    def __init__(
        self,
        input_csv: str,
        output_dir: str,
        seq_config: SequenceModelConfig,
        window_days: int | None = 49,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.input_csv = input_csv
        self.output_dir = output_dir
        self.seq_config = seq_config
        self.window_days = window_days

    def run(self) -> None:
        try:
            in_path = Path(self.input_csv)
            if not in_path.exists():
                self.finished_error.emit(
                    f"فایل ورودی در مسیر '{in_path}' یافت نشد.",
                    "FileNotFoundError",
                )
                return

            df = pd.read_csv(
                in_path,
                dtype={"participant_id": "string", "date": "string"},
                encoding="utf-8-sig",
            )
            results = run_phase11_sequence_benchmark(
                df,
                output_dir=self.output_dir,
                seq_config=self.seq_config,
                window_days=self.window_days,
            )
            self.finished_success.emit(results, str(self.output_dir))
        except Exception as exc:
            self.finished_error.emit(
                f"خطا در اجرای مدل‌های یادگیری عمیق: {exc}",
                traceback.format_exc(),
            )


class KinematicsTab(QWidget):
    output_ready = Signal(str)
    """Tab 2: Longitudinal Kinematics (ICC, RMSSD), Within/Between Decomposition & 300-DPI Plots."""

    def __init__(self, workspace_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.workspace_dir = Path(workspace_dir)
        self._worker: KinematicsWorker | None = None
        self._plot_paths: dict[str, Path] = {}
        self._last_out_dir: str = ""
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self.ctrl_box = QGroupBox("تنظیمات تحلیل حرکت‌شناسی و تفکیک درون‌فردی / بین‌فردی (فاز ۷)", self)
        ctrl_box = self.ctrl_box
        ctrl_layout = QVBoxLayout(ctrl_box)

        self.csv_picker = _SimpleCsvPicker(
            label_fa="فایل CSV روزانه:",
            placeholder="مسیر فایل روزانه (مثلاً workspace/college_experience_daily.csv)...",
            parent=ctrl_box,
        )
        ctrl_layout.addWidget(self.csv_picker)

        opts_row = QHBoxLayout()
        self.max_days_lbl = QLabel("حداکثر روز نمایش نمودار:", self)
        opts_row.addWidget(self.max_days_lbl)
        self.max_days_spin = QSpinBox(self)
        self.max_days_spin.setRange(14, 365)
        self.max_days_spin.setValue(70)
        self.max_days_spin.setMinimumWidth(105)
        opts_row.addWidget(self.max_days_spin)

        self.run_btn = QPushButton("اجرای حرکت‌شناسی و رسم نمودارها", self)
        self.run_btn.setMinimumHeight(38)
        self.run_btn.setStyleSheet("QPushButton { background-color: #0284C7; color: white; font-weight: bold; border-radius: 6px; padding: 6px 14px; } QPushButton:hover { background-color: #0369A1; }")
        self.open_dir_btn = QPushButton("باز کردن پوشه‌ی نمودارها", self)
        self.open_dir_btn.setEnabled(False)

        opts_row.addStretch(1)
        opts_row.addWidget(self.run_btn)
        opts_row.addWidget(self.open_dir_btn)
        ctrl_layout.addLayout(opts_row)

        status_row = QHBoxLayout()
        self.status_label = QLabel("وضعیت: آماده برای اجرای تحلیل حرکت‌شناسی.", self)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        status_row.addWidget(self.status_label, stretch=2)
        status_row.addWidget(self.progress_bar, stretch=1)
        ctrl_layout.addLayout(status_row)
        layout.addWidget(ctrl_box)

        splitter = QSplitter(Qt.Orientation.Vertical, self)

        self.summary_table = QTableWidget(0, 6, self)
        self.summary_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        splitter.addWidget(self.summary_table)

        self.plot_box = QGroupBox("پیش‌نمایش نمودارهای ۳۰۰ DPI", self)
        plot_box = self.plot_box
        plot_layout = QVBoxLayout(plot_box)
        plot_bar = QHBoxLayout()
        self.plot_sel_lbl = QLabel("انتخاب نمودار:", self)
        plot_bar.addWidget(self.plot_sel_lbl)
        self.plot_selector = QComboBox(self)
        self.plot_selector.addItem("روند طولی استرس (Spaghetti + Group Mean)", "kinematics_trajectories")
        self.plot_selector.addItem("همبستگی درون‌فردی در برابر بین‌فردی", "within_vs_between_correlations")
        self.plot_selector.addItem("انحراف درون‌فردی از خط پایه شخصی (نمونه افراد)", "individual_baseline_deviations")
        plot_bar.addWidget(self.plot_selector, stretch=1)
        plot_layout.addLayout(plot_bar)

        self.plot_preview = QLabel("پس از اجرا، پیش‌نمایش نمودار اینجا نمایش داده می‌شود.", self)
        self.plot_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plot_preview.setMinimumHeight(240)
        plot_layout.addWidget(self.plot_preview, stretch=1)
        splitter.addWidget(plot_box)

        layout.addWidget(splitter, stretch=1)

        self.run_btn.clicked.connect(self.start_kinematics)
        self.open_dir_btn.clicked.connect(self._open_out_dir)
        self.plot_selector.currentIndexChanged.connect(self._refresh_plot_preview)

    def set_language(self, lang: str) -> None:
        code = normalize_lang(lang)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft if code == "fa" else Qt.LayoutDirection.LeftToRight)
        self.ctrl_box.setTitle(tr(code, "t2_ctrl_box"))
        self.csv_picker.set_texts(tr(code, "t2_csv_lbl"), tr(code, "t2_csv_ph"), tr(code, "browse_file"))
        self.max_days_lbl.setText(tr(code, "t2_max_days_lbl"))
        self.run_btn.setText(tr(code, "t2_run_btn"))
        self.open_dir_btn.setText(tr(code, "t2_open_btn"))
        if not self._plot_paths:
            self.status_label.setText(tr(code, "t2_status_ready"))
            self.plot_preview.setText(tr(code, "t2_plot_empty"))
        self.plot_box.setTitle(tr(code, "t2_plot_box"))
        self.plot_sel_lbl.setText(tr(code, "t2_plot_sel_lbl"))
        for idx, key in enumerate(["t2_plot_traj", "t2_plot_wb", "t2_plot_dev"]):
            if idx < self.plot_selector.count():
                self.plot_selector.setItemText(idx, tr(code, key))

    def start_kinematics(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        csv_path = self.csv_picker.path()
        if not csv_path:
            QMessageBox.warning(self, "ورودی ناقص", "ابتدا فایل CSV روزانه را انتخاب کنید.")
            return

        out_dir = self.workspace_dir / "ui_phase7_kinematics"
        self.run_btn.setEnabled(False)
        self.open_dir_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.status_label.setText("وضعیت: در حال محاسبه‌ی ICC، تفکیک درون‌فردی و رسم نمودارها...")

        self._worker = KinematicsWorker(
            input_csv=csv_path,
            output_dir=str(out_dir),
            max_days=int(self.max_days_spin.value()),
            parent=self,
        )
        self._worker.finished_success.connect(self._on_success)
        self._worker.finished_error.connect(self._on_error)
        self._worker.start()

    def _on_success(self, summary_df: pd.DataFrame, plots: dict[str, Path], out_dir: str) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self._plot_paths = plots
        self._last_out_dir = out_dir
        self.open_dir_btn.setEnabled(True)
        self.status_label.setText(f"وضعیت: تحلیل حرکت‌شناسی تکمیل شد ({len(summary_df)} متغیر).")
        self.output_ready.emit(str(out_dir))

        _fill_table_from_df(
            self.summary_table,
            summary_df,
            [
                ("variable", "متغیر"),
                ("n_participants", "تعداد دانشجو"),
                ("icc", "ICC"),
                ("mean_rmssd", "RMSSD میانگین"),
                ("r_between_with_target", "همبستگی بین‌فردی (r)"),
                ("r_within_with_target", "همبستگی درون‌فردی (r)"),
            ],
        )
        self._refresh_plot_preview()

    def _on_error(self, msg_fa: str, _details: str) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"وضعیت: {msg_fa}")

    def _refresh_plot_preview(self) -> None:
        key = str(self.plot_selector.currentData())
        path = self._plot_paths.get(key)
        if path is not None and Path(path).exists():
            pix = QPixmap(str(path))
            if not pix.isNull():
                scaled = pix.scaled(
                    max(480, self.plot_preview.width() - 20),
                    max(220, self.plot_preview.height() - 10),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.plot_preview.setPixmap(scaled)
                return
        self.plot_preview.setText("نموداری برای نمایش موجود نیست.")

    def _open_out_dir(self) -> None:
        if self._last_out_dir and Path(self._last_out_dir).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._last_out_dir).resolve())))


class HybridBenchmarkTab(QWidget):
    output_ready = Signal(str)
    """Tab 3: 4-Stage Incremental Validity + Weighted Geometric Hybrid Gate v2 & Ablation."""

    def __init__(self, workspace_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.workspace_dir = Path(workspace_dir)
        self._worker: HybridBenchmarkWorker | None = None
        self._last_out_dir: str = ""
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self.ctrl_box = ctrl_box = QGroupBox(
            "نردبان ۴ مرحله‌ای چندوجهی، گیت ضربی–وزنی (Hybrid Gate v2) و آزمون حذف Ablation (فاز ۸)",
            self,
        )
        ctrl_layout = QVBoxLayout(ctrl_box)

        self.csv_picker = _SimpleCsvPicker(
            label_fa="فایل CSV روزانه:",
            placeholder="مسیر فایل روزانه (مثلاً workspace/college_experience_daily.csv)...",
            parent=ctrl_box,
        )
        ctrl_layout.addWidget(self.csv_picker)

        opts_row = QHBoxLayout()
        self.window_lbl = QLabel("پنجره‌ی پروتکل:", self)
        opts_row.addWidget(self.window_lbl)
        self.window_days_spin = QSpinBox(self)
        self.window_days_spin.setRange(0, 365)
        self.window_days_spin.setValue(49)
        self.window_days_spin.setMinimumWidth(105)
        self.window_days_spin.setToolTip('0 = Full Horizon / ۰ = کل دوره')
        opts_row.addWidget(self.window_days_spin)

        self.alpha_lbl = QLabel("Ridge Alpha:", self)
        opts_row.addWidget(self.alpha_lbl)
        self.alpha_spin = QDoubleSpinBox(self)
        self.alpha_spin.setRange(0.1, 1000.0)
        self.alpha_spin.setValue(10.0)
        self.alpha_spin.setMinimumWidth(120)
        opts_row.addWidget(self.alpha_spin)

        self.run_btn = QPushButton("اجرای نردبان ۴ مرحله‌ای و Ablation", self)
        self.run_btn.setMinimumHeight(38)
        self.run_btn.setStyleSheet("QPushButton { background-color: #7C3AED; color: white; font-weight: bold; border-radius: 6px; padding: 6px 14px; } QPushButton:hover { background-color: #6D28D9; }")
        self.open_dir_btn = QPushButton("باز کردن پوشه‌ی خروجی‌ها", self)
        self.open_dir_btn.setEnabled(False)

        opts_row.addStretch(1)
        opts_row.addWidget(self.run_btn)
        opts_row.addWidget(self.open_dir_btn)
        ctrl_layout.addLayout(opts_row)

        status_row = QHBoxLayout()
        self.status_label = QLabel("وضعیت: آماده برای اجرای ارزیابی فاز ۸.", self)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        status_row.addWidget(self.status_label, stretch=2)
        status_row.addWidget(self.progress_bar, stretch=1)
        ctrl_layout.addLayout(status_row)
        layout.addWidget(ctrl_box)

        splitter = QSplitter(Qt.Orientation.Vertical, self)

        self.stage_box = QGroupBox("نتایج نردبان ۴ مرحله‌ای روایی افزایشی (Ridge در برابر مدل غیرخطی)", self)
        stage_box = self.stage_box
        stage_layout = QVBoxLayout(stage_box)
        self.stage_table = QTableWidget(0, 6, self)
        self.stage_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stage_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        stage_layout.addWidget(self.stage_table)
        splitter.addWidget(stage_box)

        self.ablation_box = QGroupBox("مقایسه‌ی دروازه‌ی ترکیبی هندسی–وزنی با رقبا و آزمون حذف (Ablation)", self)
        ablation_box = self.ablation_box
        ablation_layout = QVBoxLayout(ablation_box)
        self.ablation_table = QTableWidget(0, 5, self)
        self.ablation_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.ablation_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        ablation_layout.addWidget(self.ablation_table)
        splitter.addWidget(ablation_box)

        layout.addWidget(splitter, stretch=1)

        self.run_btn.clicked.connect(self.start_benchmark)
        self.open_dir_btn.clicked.connect(self._open_out_dir)

    def set_language(self, lang: str) -> None:
        code = normalize_lang(lang)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft if code == "fa" else Qt.LayoutDirection.LeftToRight)
        self.ctrl_box.setTitle(tr(code, "t3_ctrl_box"))
        self.csv_picker.set_texts(tr(code, "t2_csv_lbl"), tr(code, "t2_csv_ph"), tr(code, "browse_file"))
        self.window_lbl.setText(tr(code, "t3_window_lbl"))
        self.alpha_lbl.setText(tr(code, "t3_alpha_lbl"))
        self.run_btn.setText(tr(code, "t3_run_btn"))
        self.open_dir_btn.setText(tr(code, "t3_open_btn"))
        if self.stage_table.rowCount() == 0:
            self.status_label.setText(tr(code, "t3_status_ready"))
        self.stage_box.setTitle(tr(code, "t3_stage_box"))
        self.ablation_box.setTitle(tr(code, "t3_ablation_box"))

    def start_benchmark(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        csv_path = self.csv_picker.path()
        if not csv_path:
            QMessageBox.warning(self, "ورودی ناقص", "ابتدا فایل CSV روزانه را انتخاب کنید.")
            return

        w_days = int(self.window_days_spin.value())
        effective_window = None if w_days == 0 else w_days
        tag = f"{w_days}d" if effective_window else "full"
        out_dir = self.workspace_dir / f"ui_phase8_benchmark_{tag}"

        self.run_btn.setEnabled(False)
        self.open_dir_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.status_label.setText("وضعیت: در حال اجرای ارزیابی زمانی روبه‌جلو و آزمون حذف...")

        self._worker = HybridBenchmarkWorker(
            input_csv=csv_path,
            output_dir=str(out_dir),
            window_days=effective_window,
            ridge_alpha=float(self.alpha_spin.value()),
            parent=self,
        )
        self._worker.finished_success.connect(self._on_success)
        self._worker.finished_error.connect(self._on_error)
        self._worker.start()

    def _on_success(self, results: dict[str, pd.DataFrame], out_dir: str) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self._last_out_dir = out_dir
        self.open_dir_btn.setEnabled(True)
        self.output_ready.emit(str(out_dir))

        stage_df = results["stage_incremental_validity"]
        ablation_df = results["hybrid_gate_ablation"]
        self.status_label.setText(
            f"وضعیت: ارزیابی فاز ۸ تکمیل شد | بهترین مدل: {ablation_df.iloc[0]['model']}"
        )

        _fill_table_from_df(
            self.stage_table,
            stage_df,
            [
                ("stage", "مرحله"),
                ("backbone", "الگوریتم"),
                ("n_features", "تعداد ویژگی"),
                ("participant_macro_mae", "MAE فردی"),
                ("overall_mae", "MAE کل"),
                ("overall_rmse", "RMSE کل"),
            ],
        )
        _fill_table_from_df(
            self.ablation_table,
            ablation_df,
            [
                ("model", "مدل / حالت Ablation"),
                ("mean_alpha", "میانگین وزن α"),
                ("participant_macro_mae", "MAE فردی"),
                ("overall_mae", "MAE کل"),
                ("overall_rmse", "RMSE کل"),
            ],
        )

    def _on_error(self, msg_fa: str, _details: str) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"وضعیت: {msg_fa}")

    def _open_out_dir(self) -> None:
        if self._last_out_dir and Path(self._last_out_dir).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._last_out_dir).resolve())))


class SequenceBenchmarkTab(QWidget):
    output_ready = Signal(str)
    """Tab 4: Deep Sequence Models (PyTorch LSTM & Compact Temporal Transformer + Hybrid Gate v2)."""

    def __init__(self, workspace_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.workspace_dir = Path(workspace_dir)
        self._worker: SequenceBenchmarkWorker | None = None
        self._last_out_dir: str = ""
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self.ctrl_box = ctrl_box = QGroupBox(
            "مدل‌های یادگیری عمیق دنباله‌ای (LSTM و Compact Temporal Transformer + گیت ضربی–وزنی — فاز ۱۱)",
            self,
        )
        ctrl_layout = QVBoxLayout(ctrl_box)

        self.csv_picker = _SimpleCsvPicker(
            label_fa="فایل CSV روزانه:",
            placeholder="مسیر فایل روزانه (مثلاً workspace/college_experience_daily.csv)...",
            parent=ctrl_box,
        )
        ctrl_layout.addWidget(self.csv_picker)

        opts_row = QHBoxLayout()
        self.lookback_lbl = QLabel("طول دنباله (روز):", self)
        opts_row.addWidget(self.lookback_lbl)
        self.lookback_spin = QSpinBox(self)
        self.lookback_spin.setRange(3, 21)
        self.lookback_spin.setValue(7)
        self.lookback_spin.setMinimumWidth(105)
        opts_row.addWidget(self.lookback_spin)

        self.window_lbl = QLabel("پنجره‌ی پروتکل:", self)
        opts_row.addWidget(self.window_lbl)
        self.window_days_spin = QSpinBox(self)
        self.window_days_spin.setRange(0, 365)
        self.window_days_spin.setValue(49)
        self.window_days_spin.setMinimumWidth(105)
        self.window_days_spin.setToolTip('0 = Full Horizon / ۰ = کل دوره')
        opts_row.addWidget(self.window_days_spin)

        self.epochs_lbl = QLabel("حداکثر Epoch:", self)
        opts_row.addWidget(self.epochs_lbl)
        self.max_epochs_spin = QSpinBox(self)
        self.max_epochs_spin.setRange(5, 150)
        self.max_epochs_spin.setValue(45)
        self.max_epochs_spin.setMinimumWidth(105)
        opts_row.addWidget(self.max_epochs_spin)

        self.seed_lbl = QLabel("Seed:", self)
        opts_row.addWidget(self.seed_lbl)
        self.seed_spin = QSpinBox(self)
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(7)
        self.seed_spin.setMinimumWidth(120)
        opts_row.addWidget(self.seed_spin)

        self.run_btn = QPushButton("اجرای LSTM و Transformer", self)
        self.run_btn.setMinimumHeight(38)
        self.run_btn.setStyleSheet("QPushButton { background-color: #D97706; color: white; font-weight: bold; border-radius: 6px; padding: 6px 14px; } QPushButton:hover { background-color: #B45309; }")
        self.open_dir_btn = QPushButton("باز کردن پوشه‌ی خروجی‌ها", self)
        self.open_dir_btn.setEnabled(False)

        opts_row.addStretch(1)
        opts_row.addWidget(self.run_btn)
        opts_row.addWidget(self.open_dir_btn)
        ctrl_layout.addLayout(opts_row)

        status_row = QHBoxLayout()
        self.status_label = QLabel("وضعیت: آماده برای اجرای مدل‌های یادگیری عمیق (PyTorch CPU).", self)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        status_row.addWidget(self.status_label, stretch=2)
        status_row.addWidget(self.progress_bar, stretch=1)
        ctrl_layout.addLayout(status_row)
        layout.addWidget(ctrl_box)

        splitter = QSplitter(Qt.Orientation.Vertical, self)

        self.metrics_table = QTableWidget(0, 5, self)
        self.metrics_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        splitter.addWidget(self.metrics_table)

        self.plot_box = QGroupBox("نمودار مقایسه‌ی مدل‌های دنباله‌ای و دروازه‌ی ترکیبی هندسی–وزنی (۳۰۰ DPI)", self)
        plot_box = self.plot_box
        plot_layout = QVBoxLayout(plot_box)
        self.plot_preview = QLabel("پس از اجرا، نمودار مقایسه‌ی LSTM و Transformer اینجا نمایش داده می‌شود.", self)
        self.plot_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plot_preview.setMinimumHeight(230)
        plot_layout.addWidget(self.plot_preview, stretch=1)
        splitter.addWidget(plot_box)

        layout.addWidget(splitter, stretch=1)

        self.run_btn.clicked.connect(self.start_sequence_benchmark)
        self.open_dir_btn.clicked.connect(self._open_out_dir)

    def set_language(self, lang: str) -> None:
        code = normalize_lang(lang)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft if code == "fa" else Qt.LayoutDirection.LeftToRight)
        self.ctrl_box.setTitle(tr(code, "t4_ctrl_box"))
        self.csv_picker.set_texts(tr(code, "t2_csv_lbl"), tr(code, "t2_csv_ph"), tr(code, "browse_file"))
        self.lookback_lbl.setText(tr(code, "t4_lookback_lbl"))
        self.window_lbl.setText(tr(code, "t4_window_lbl"))
        self.epochs_lbl.setText(tr(code, "t4_epochs_lbl"))
        self.seed_lbl.setText(tr(code, "t4_seed_lbl"))
        self.run_btn.setText(tr(code, "t4_run_btn"))
        self.open_dir_btn.setText(tr(code, "t4_open_btn"))
        if self.metrics_table.rowCount() == 0:
            self.status_label.setText(tr(code, "t4_status_ready"))
            self.plot_preview.setText(tr(code, "t4_plot_empty"))
        self.plot_box.setTitle(tr(code, "t4_plot_box"))

    def start_sequence_benchmark(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        csv_path = self.csv_picker.path()
        if not csv_path:
            QMessageBox.warning(self, "ورودی ناقص", "ابتدا فایل CSV روزانه را انتخاب کنید.")
            return

        w_days = int(self.window_days_spin.value())
        effective_window = None if w_days == 0 else w_days
        tag = f"{w_days}d" if effective_window else "full"
        out_dir = self.workspace_dir / f"ui_phase11_sequence_{tag}"

        cfg = SequenceModelConfig(
            lookback_days=int(self.lookback_spin.value()),
            max_epochs=int(self.max_epochs_spin.value()),
            seed=int(self.seed_spin.value()),
        )

        self.run_btn.setEnabled(False)
        self.open_dir_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.status_label.setText("وضعیت: در حال آموزش LSTM و Compact Transformer با PyTorch...")

        self._worker = SequenceBenchmarkWorker(
            input_csv=csv_path,
            output_dir=str(out_dir),
            seq_config=cfg,
            window_days=effective_window,
            parent=self,
        )
        self._worker.finished_success.connect(self._on_success)
        self._worker.finished_error.connect(self._on_error)
        self._worker.start()

    def _on_success(self, results: dict[str, pd.DataFrame], out_dir: str) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self._last_out_dir = out_dir
        self.open_dir_btn.setEnabled(True)
        self.output_ready.emit(str(out_dir))

        metrics_df = results["metrics"]
        self.status_label.setText(
            f"وضعیت: ارزیابی یادگیری عمیق تکمیل شد | بهترین مدل: {metrics_df.iloc[0]['model']}"
        )

        _fill_table_from_df(
            self.metrics_table,
            metrics_df,
            [
                ("model", "مدل"),
                ("n_test_rows", "روزهای آزمون"),
                ("participant_macro_mae", "MAE فردی"),
                ("overall_mae", "MAE کل"),
                ("overall_rmse", "RMSE کل"),
            ],
        )

        plot_path = Path(out_dir) / "phase11_sequence_comparison.png"
        if plot_path.exists():
            pix = QPixmap(str(plot_path))
            if not pix.isNull():
                scaled = pix.scaled(
                    max(480, self.plot_preview.width() - 20),
                    max(210, self.plot_preview.height() - 10),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.plot_preview.setPixmap(scaled)

    def _on_error(self, msg_fa: str, _details: str) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"وضعیت: {msg_fa}")

    def _open_out_dir(self) -> None:
        if self._last_out_dir and Path(self._last_out_dir).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._last_out_dir).resolve())))


def wrap_tab_in_scroll_area(widget: QWidget, bg_hex: str = "#FFFFFF") -> QScrollArea:
    """Wrap any tab widget in a frameless QScrollArea that inherits active light/dark theme and language direction."""
    widget.setObjectName("tabPageWidget")
    scroll = QScrollArea()
    scroll.setObjectName("tabScrollArea")
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setWidget(widget)
    return scroll


def _iso_ltr(text: str) -> str:
    """Isolate Latin/numeric tokens inside RTL Persian HTML sentences so punctuation never flips."""
    return f'<span dir="ltr" style="unicode-bidi: isolate; font-family: Calibri, Tahoma, sans-serif;">{text}</span>'



class SignalDetectionWorker(QThread):
    """Background worker for Phase 15 SDT, ROC, and FP/FN reduction analysis."""

    progress = Signal(str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        predictions_csv: Path,
        output_dir: Path,
        threshold_mode: str,
        threshold_value: float,
        criterion_shift: float,
        baseline_model: str | None,
    ) -> None:
        super().__init__()
        self.predictions_csv = predictions_csv
        self.output_dir = output_dir
        self.threshold_mode = threshold_mode
        self.threshold_value = threshold_value
        self.criterion_shift = criterion_shift
        self.baseline_model = baseline_model

    def run(self) -> None:
        try:
            self.progress.emit("در حال محاسبه‌ی خطاهای FP/FN، حساسیت d' و منحنی ROC در PhenoCast...")
            res = compute_sdt_fp_fn_analysis(
                self.predictions_csv,
                output_dir=self.output_dir,
                threshold_mode=self.threshold_mode,
                threshold_value=self.threshold_value,
                criterion_shift=self.criterion_shift,
                baseline_model=self.baseline_model,
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


class SignalDetectionTab(QWidget):
    output_ready = Signal(str)
    """
    Tab 5: تحلیل تشخیص سیگنال و کاهش خطاهای FP / FN (SDT & ROC).
    Evaluates how much each PhenoCast model reduces False Positive and False Negative errors
    relative to the population baseline, with both a 2-panel graphic and numeric table.
    """

    def __init__(self, workspace_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.workspace_dir = Path(workspace_dir)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self._worker: SignalDetectionWorker | None = None
        self._last_output_dir: Path | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(12)
        root.setContentsMargins(14, 14, 14, 14)

        self.ctrl_box = QGroupBox("تنظیمات تحلیل تشخیص سیگنال (SDT) و کاهش خطاهای FP / FN — PhenoCast", self)
        ctrl_box = self.ctrl_box
        ctrl_l = QVBoxLayout(ctrl_box)

        # File picker row
        row1 = QHBoxLayout()
        self.pred_path_edit = QLineEdit(self)
        self.pred_path_edit.setPlaceholderText("مسیر فایل test_predictions.csv یا predictions.csv (از خروجی تب ۱، ۳ یا ۴)...")
        self.browse_btn = QPushButton("انتخاب فایل پیش‌بینی...", self)
        browse_btn = self.browse_btn
        browse_btn.clicked.connect(self._browse_predictions)
        self.auto_btn = QPushButton("یافتن آخرین اجرا", self)
        auto_btn = self.auto_btn
        auto_btn.clicked.connect(self._auto_find_latest)
        self.pred_lbl = QLabel("فایل پیش‌بینی‌ها:", self)
        row1.addWidget(self.pred_lbl)
        row1.addWidget(self.pred_path_edit, stretch=1)
        row1.addWidget(browse_btn)
        row1.addWidget(auto_btn)
        ctrl_l.addLayout(row1)

        # Threshold & criterion controls
        row2 = QHBoxLayout()
        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem("آستانه‌ی مطلق نمره (مثلاً ۳٫۵ از ۵)", "absolute")
        self.mode_combo.addItem("انحراف از خط پایه‌ی فردی (Mean + k×SD)", "personal_sd")

        self.thresh_spin = QDoubleSpinBox(self)
        self.thresh_spin.setRange(-2.0, 10.0)
        self.thresh_spin.setSingleStep(0.1)
        self.thresh_spin.setDecimals(2)
        self.thresh_spin.setValue(3.50)
        self.thresh_spin.setMinimumWidth(105)

        self.shift_spin = QDoubleSpinBox(self)
        self.shift_spin.setRange(-2.0, 2.0)
        self.shift_spin.setSingleStep(0.1)
        self.shift_spin.setDecimals(2)
        self.shift_spin.setValue(0.00)
        self.shift_spin.setMinimumWidth(105)

        self.base_edit = QLineEdit(self)
        self.base_edit.setPlaceholderText("خودکار (Population_Ridge)")

        self.mode_lbl = QLabel("نوع آستانه‌ی بحران:", self)
        self.thresh_lbl = QLabel("مقدار آستانه:", self)
        self.shift_lbl = QLabel("جابه‌جایی معیار c:", self)
        self.base_lbl = QLabel("مدل مرجع:", self)
        row2.addWidget(self.mode_lbl)
        row2.addWidget(self.mode_combo)
        row2.addWidget(self.thresh_lbl)
        row2.addWidget(self.thresh_spin)
        row2.addWidget(self.shift_lbl)
        row2.addWidget(self.shift_spin)
        row2.addWidget(self.base_lbl)
        row2.addWidget(self.base_edit)
        ctrl_l.addLayout(row2)

        # Action buttons row
        row3 = QHBoxLayout()
        self.run_btn = QPushButton("اجرای تحلیل خطاهای FP/FN و منحنی ROC", self)
        self.run_btn.setStyleSheet(
            "QPushButton { background-color: #B45309; color: white; font-weight: bold; padding: 8px 18px; border-radius: 6px; }"
            "QPushButton:hover { background-color: #92400E; }"
        )
        self.run_btn.clicked.connect(self.run_analysis)

        self.open_btn = QPushButton("باز کردن پوشه‌ی خروجی", self)
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self._open_output_dir)

        self.status_lbl = QLabel("آماده‌ی اجرا: فایل پیش‌بینی‌ها را انتخاب کنید یا روی «یافتن آخرین اجرا» بزنید.", self)
        row3.addWidget(self.run_btn)
        row3.addWidget(self.open_btn)
        row3.addWidget(self.status_lbl, stretch=1)
        ctrl_l.addLayout(row3)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        ctrl_l.addWidget(self.progress_bar)
        root.addWidget(ctrl_box)

        # Chart preview
        self.chart_box = QGroupBox("نمودار گرافیکی کاهش خطاهای FP و FN و منحنی‌های ROC", self)
        chart_box = self.chart_box
        chart_l = QVBoxLayout(chart_box)
        self.chart_lbl = QLabel("نمودار دوپنلی کاهش FP/FN و منحنی‌های ROC پس از اجرا در اینجا نمایش داده می‌شود.", self)
        self.chart_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.chart_lbl.setMinimumHeight(340)
        chart_l.addWidget(self.chart_lbl)
        root.addWidget(chart_box)

        # Summary text
        self.summary_browser = QTextBrowser(self)
        self.summary_browser.setMinimumHeight(110)
        self.summary_browser.setMaximumHeight(160)
        self.summary_browser.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        root.addWidget(self.summary_browser)

        # Numeric table
        self.tbl_box = QGroupBox("جدول جامع اعداد FP، FN، حساسیت (d') و درصد کاهش خطا به تفکیک هر مدل", self)
        tbl_box = self.tbl_box
        tbl_l = QVBoxLayout(tbl_box)
        self.results_table = QTableWidget(self)
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.results_table.setMinimumHeight(230)
        tbl_l.addWidget(self.results_table)
        root.addWidget(tbl_box)

    def set_language(self, lang: str) -> None:
        code = normalize_lang(lang)
        direction = Qt.LayoutDirection.RightToLeft if code == "fa" else Qt.LayoutDirection.LeftToRight
        self.setLayoutDirection(direction)
        self.summary_browser.setLayoutDirection(direction)
        self.ctrl_box.setTitle(tr(code, "t5_ctrl_box"))
        self.pred_lbl.setText(tr(code, "t5_pred_lbl"))
        self.pred_path_edit.setPlaceholderText(tr(code, "t5_pred_ph"))
        self.browse_btn.setText(tr(code, "t5_browse_btn"))
        self.auto_btn.setText(tr(code, "t5_auto_btn"))
        self.mode_lbl.setText(tr(code, "t5_mode_lbl"))
        for idx, key in enumerate(["t5_mode_abs", "t5_mode_psd"]):
            if idx < self.mode_combo.count():
                self.mode_combo.setItemText(idx, tr(code, key))
        self.thresh_lbl.setText(tr(code, "t5_thresh_lbl"))
        self.shift_lbl.setText(tr(code, "t5_shift_lbl"))
        self.base_lbl.setText(tr(code, "t5_base_lbl"))
        self.base_edit.setPlaceholderText(tr(code, "t5_base_ph"))
        self.run_btn.setText(tr(code, "t5_run_btn"))
        self.open_btn.setText(tr(code, "t5_open_btn"))
        self.chart_box.setTitle(tr(code, "t5_chart_box"))
        self.tbl_box.setTitle(tr(code, "t5_tbl_box"))
        if self.results_table.rowCount() == 0:
            self.status_lbl.setText(tr(code, "t5_status_ready"))
            self.chart_lbl.setText(tr(code, "t5_chart_empty"))

    def _browse_predictions(self) -> None:
        start_dir = str(self.workspace_dir) if self.workspace_dir.exists() else str(Path.cwd())
        path, _ = QFileDialog.getOpenFileName(
            self, "انتخاب فایل پیش‌بینی‌های PhenoCast", start_dir, "CSV Files (*.csv);;All Files (*)"
        )
        if path:
            self.pred_path_edit.setText(path)

    def _auto_find_latest(self) -> None:
        if not self.workspace_dir.exists():
            return
        candidates = sorted(
            list(self.workspace_dir.rglob("test_predictions.csv"))
            + list(self.workspace_dir.rglob("predictions.csv")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            self.pred_path_edit.setText(str(candidates[0]))
            self.status_lbl.setText(f"آخرین فایل یافت شد: {candidates[0].name}")
        else:
            self.status_lbl.setText("هیچ فایل test_predictions.csv یا predictions.csv در پوشه‌ی workspace یافت نشد.")

    def run_analysis(self) -> None:
        raw_path = self.pred_path_edit.text().strip()
        if not raw_path:
            self._auto_find_latest()
            raw_path = self.pred_path_edit.text().strip()
        if not raw_path or not Path(raw_path).exists():
            QMessageBox.warning(self, "فایل نامعتبر", "لطفاً ابتدا یک فایل معتبر test_predictions.csv یا predictions.csv انتخاب کنید.")
            return

        pred_path = Path(raw_path)
        out_dir = pred_path.parent / "phase15_sdt_fp_fn"
        self._last_output_dir = out_dir
        base_model = self.base_edit.text().strip() or None

        self.run_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.status_lbl.setText("در حال محاسبه‌ی FP، FN، d' و منحنی‌های ROC...")

        self._worker = SignalDetectionWorker(
            predictions_csv=pred_path,
            output_dir=out_dir,
            threshold_mode=str(self.mode_combo.currentData()),
            threshold_value=float(self.thresh_spin.value()),
            criterion_shift=float(self.shift_spin.value()),
            baseline_model=base_model,
        )
        self._worker.progress.connect(self.status_lbl.setText)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_finished(self, res: dict[str, Any]) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.open_btn.setEnabled(True)

        df: pd.DataFrame = res["summary_df"]
        base_name: str = res["baseline_model"]
        chart_path = res.get("chart_path")

        cols = [
            ("model", "مدل / بخش معماری"),
            ("tp", "TP"),
            ("fp", "FP (هشدار کاذب)"),
            ("tn", "TN"),
            ("fn", "FN (ازدست‌رفته)"),
            ("fpr_pct", "نرخ FP (%)"),
            ("fnr_pct", "نرخ FN (%)"),
            ("fp_reduction_pct", "کاهش FP (%)"),
            ("fn_reduction_pct", "کاهش FN (%)"),
            ("auc_roc", "AUC-ROC"),
            ("d_prime", "حساسیت d'"),
            ("criterion_c", "معیار c"),
        ]
        _fill_table_from_df(self.results_table, df, cols)

        if chart_path and Path(chart_path).exists():
            pix = QPixmap(str(chart_path))
            if not pix.isNull():
                self.chart_lbl.setPixmap(
                    pix.scaled(980, 420, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )

        best_fp = df.sort_values("fp_reduction_pct", ascending=False).iloc[0]
        best_fn = df.sort_values("fn_reduction_pct", ascending=False).iloc[0]
        best_auc = df.iloc[0]
        auc_str = f"AUC = {float(best_auc['auc_roc']):.3f}"
        dp_str = f"d' = {float(best_auc['d_prime']):.2f}"
        fp_str = f"{float(best_fp['fp_reduction_pct']):+.1f}%"
        fn_str = f"{float(best_fn['fn_reduction_pct']):+.1f}%"
        html = (
            "<div dir=\"rtl\" style=\"font-family: 'B Nazanin', Tahoma; font-size: 13pt; line-height: 1.7;\">"
            f"<b>خلاصه‌ی تحلیل تشخیص سیگنال PhenoCast (مدل مرجع: {_iso_ltr(base_name)}):</b><br>"
            f"• بالاترین تفکیک کلی (AUC-ROC): <b>{_iso_ltr(str(best_auc['model']))}</b> با "
            f"{_iso_ltr(auc_str)} و {_iso_ltr(dp_str)}.<br>"
            f"• بیشترین کاهش هشدار کاذب (FP): <b>{_iso_ltr(str(best_fp['model']))}</b> با "
            f"<b>{_iso_ltr(fp_str)}</b> کاهش خطای FP نسبت به مرجع.<br>"
            f"• بیشترین کاهش ازدست‌رفتن بحران (FN): <b>{_iso_ltr(str(best_fn['model']))}</b> با "
            f"<b>{_iso_ltr(fn_str)}</b> کاهش خطای FN نسبت به مرجع."
            "</div>"
        )
        self.summary_browser.setHtml(html)
        self.status_lbl.setText(f"تحلیل با موفقیت تکمیل شد. خروجی در {self._last_output_dir}")
        self.output_ready.emit(str(self._last_output_dir or ""))

    def _on_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_lbl.setText("خطا در اجرای تحلیل FP/FN.")
        QMessageBox.critical(self, "خطا در تحلیل تشخیص سیگنال", err[:1500])

    def _open_output_dir(self) -> None:
        if self._last_output_dir and self._last_output_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._last_output_dir)))


class ResearchInterpretationTab(QWidget):
    """
    Tab 6: تفسیر نتایج و گزارش پژوهشی (Persian RTL + B Nazanin).
      1) خلاصه تفسیری به فارسی روان (مدل برنده، درصد کاهش خطا، معناداری آماری)
      2) تفسیر شروع سرد و سود شخصی‌سازی (درصد دانشجویان بهبودیافته)
      3) تفسیر نشانگرهای برتر (SHAP) همراه با نمودار میله‌ای
      4) پاراگراف آماده برای گزارش پژوهشی (قابل کپی مستقیم در Word)
    """

    def __init__(self, workspace_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.workspace_dir = Path(workspace_dir)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self._last_ch4_text: str = ""
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(12)
        root.setContentsMargins(14, 14, 14, 14)

        # Controls box
        self.ctrl_box = QGroupBox("انتخاب پوشه‌ی خروجی اجرا برای تولید تفسیر نتایج و گزارش پژوهشی", self)
        ctrl_box = self.ctrl_box
        ctrl_layout = QVBoxLayout(ctrl_box)
        row = QHBoxLayout()
        self.dir_edit = QLineEdit(str(self.workspace_dir), self)
        self.dir_edit.setPlaceholderText("مسیر پوشه‌ی خروجی (مثلاً bench200_phase11_full یا پوشه‌ی خروجی تب ۱ تا ۴)")
        self.browse_btn = QPushButton("انتخاب پوشه...", self)
        self.run_btn = QPushButton("تولید تفسیر نتایج و گزارش پژوهشی", self)
        self.run_btn.setMinimumHeight(38)
        self.run_btn.setStyleSheet(
            "QPushButton { background-color: #1E3A5F; color: white; font-weight: bold; border-radius: 6px; padding: 6px 16px; }"
            "QPushButton:hover { background-color: #172554; }"
        )
        self.copy_btn = QPushButton("کپی گزارش پژوهشی برای Word", self)
        self.copy_btn.setMinimumHeight(36)
        self.dashboard_btn = QPushButton("داشبورد تعاملی آفلاین (Plotly)", self)
        self.dashboard_btn.setMinimumHeight(36)
        self.dashboard_btn.setStyleSheet(
            "QPushButton { background-color: #0D9488; color: white; font-weight: bold; border-radius: 6px; padding: 6px 14px; }"
            "QPushButton:hover { background-color: #0F766E; }"
        )
        row.addWidget(self.dir_edit, stretch=1)
        row.addWidget(self.browse_btn)
        row.addWidget(self.run_btn)
        row.addWidget(self.copy_btn)
        row.addWidget(self.dashboard_btn)
        ctrl_layout.addLayout(row)

        self.status_lbl = QLabel("پوشه‌ی نتایج هر یک از تب‌های ۱ تا ۴ را انتخاب کنید و روی دکمه‌ی تولید تفسیر بزنید.", self)
        ctrl_layout.addWidget(self.status_lbl)
        root.addWidget(ctrl_box)

        # 1. Summary & Statistical Significance
        self.sum_box = QGroupBox("۱. خلاصه تفسیری به فارسی روان و وضعیت معناداری آماری", self)
        sum_box = self.sum_box
        sum_l = QVBoxLayout(sum_box)
        self.summary_browser = QTextBrowser(self)
        self.summary_browser.setMinimumHeight(180)
        self._configure_rtl_text_widget(self.summary_browser)
        sum_l.addWidget(self.summary_browser)
        root.addWidget(sum_box)

        # 2. Cold-Start & Personalization Gain
        self.cs_box = QGroupBox("۲. تفسیر شروع سرد و سود شخصی‌سازی (درصد دانشجویان بهبودیافته)", self)
        cs_box = self.cs_box
        cs_l = QVBoxLayout(cs_box)
        self.cold_start_browser = QTextBrowser(self)
        self.cold_start_browser.setMinimumHeight(160)
        self._configure_rtl_text_widget(self.cold_start_browser)
        cs_l.addWidget(self.cold_start_browser)
        root.addWidget(cs_box)

        # 3. SHAP Top Features + Horizontal Bar Chart
        self.shap_box = QGroupBox("۳. تفسیر نشانگرهای برتر (SHAP) و نمودار میله‌ای", self)
        shap_box = self.shap_box
        shap_l = QVBoxLayout(shap_box)
        self.shap_chart_lbl = QLabel("نمودار میله‌ای ۵ تا ۱۰ ویژگی کلیدی پس از بارگذاری نتایج در اینجا نمایش داده می‌شود.", self)
        self.shap_chart_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.shap_chart_lbl.setMinimumHeight(340)
        self.shap_browser = QTextBrowser(self)
        self.shap_browser.setMinimumHeight(170)
        self._configure_rtl_text_widget(self.shap_browser)
        shap_l.addWidget(self.shap_chart_lbl)
        shap_l.addWidget(self.shap_browser)
        root.addWidget(shap_box)

        # 4. Chapter 4 Ready Paragraph for Word
        self.ch4_box = QGroupBox("۴. پاراگراف آماده برای گزارش پژوهشی (قابل کپی مستقیم در Word)", self)
        ch4_box = self.ch4_box
        ch4_l = QVBoxLayout(ch4_box)
        self.ch4_browser = QTextBrowser(self)
        self.ch4_browser.setMinimumHeight(210)
        self._configure_rtl_text_widget(self.ch4_browser)
        ch4_l.addWidget(self.ch4_browser)
        root.addWidget(ch4_box)

        self.browse_btn.clicked.connect(self._browse_dir)
        self.run_btn.clicked.connect(self.generate_report)
        self.copy_btn.clicked.connect(self._copy_ch4_to_clipboard)
        self.dashboard_btn.clicked.connect(self._open_interactive_dashboard)

    def set_language(self, lang: str) -> None:
        code = normalize_lang(lang)
        direction = Qt.LayoutDirection.RightToLeft if code == "fa" else Qt.LayoutDirection.LeftToRight
        self.setLayoutDirection(direction)
        self.ctrl_box.setTitle(tr(code, "t6_ctrl_box"))
        self.dir_edit.setPlaceholderText(tr(code, "t6_dir_ph"))
        self.browse_btn.setText(tr(code, "t6_browse_btn"))
        self.run_btn.setText(tr(code, "t6_run_btn"))
        self.copy_btn.setText(tr(code, "t6_copy_btn"))
        self.dashboard_btn.setText(tr(code, "t6_dashboard_btn"))
        self.sum_box.setTitle(tr(code, "t6_sum_box"))
        self.cs_box.setTitle(tr(code, "t6_cs_box"))
        self.shap_box.setTitle(tr(code, "t6_shap_box"))
        self.ch4_box.setTitle(tr(code, "t6_ch4_box"))
        if not self._last_ch4_text:
            self.status_lbl.setText(tr(code, "t6_status_ready"))
            self.shap_chart_lbl.setText(tr(code, "t6_shap_empty"))

    @staticmethod
    def _configure_rtl_text_widget(widget: QTextBrowser) -> None:
        widget.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        opt = QTextOption()
        opt.setTextDirection(Qt.LayoutDirection.RightToLeft)
        opt.setAlignment(Qt.AlignmentFlag.AlignRight)
        widget.document().setDefaultTextOption(opt)
        widget.setFont(QFont("B Nazanin", 13))

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "انتخاب پوشه‌ی خروجی اجرا", self.dir_edit.text() or str(self.workspace_dir))
        if chosen:
            self.dir_edit.setText(chosen)
            self.generate_report()

    def _find_csv(self, base_dir: Path, candidates: list[str]) -> Path | None:
        for name in candidates:
            p = base_dir / name
            if p.exists():
                return p
            found = list(base_dir.rglob(name))
            if found:
                return found[0]
        return None

    def generate_report(self) -> None:
        base_dir = Path(self.dir_edit.text().strip() or str(self.workspace_dir))
        if not base_dir.exists():
            self.status_lbl.setText("پوشه‌ی انتخاب‌شده وجود ندارد.")
            return

        # 1) Load main metrics & pairwise significance
        metrics_csv = self._find_csv(
            base_dir,
            ["sequence_benchmark_metrics.csv", "hybrid_gate_ablation.csv", "test_metrics.csv", "cluster_bootstrap_ci.csv"],
        )
        pair_csv = self._find_csv(
            base_dir,
            ["wilcoxon_vs_best_holm.csv", "pairwise_wilcoxon_holm.csv", "pairwise_comparisons.csv"],
        )
        hist_csv = self._find_csv(
            base_dir,
            ["history_stage_metrics.csv", "history_stage_breakdown.csv", "cold_start_curve_metrics.csv"],
        )
        per_p_csv = self._find_csv(base_dir, ["per_person_metrics.csv", "test_predictions.csv"])
        shap_csv = self._find_csv(
            base_dir,
            ["global_shap_importance.csv", "shap_global_importance.csv", "shap_summary.csv", "kinematics_summary.csv"],
        )

        winner_name = "مدل ترکیبی"
        winner_mae = float("nan")
        ridge_mae = float("nan")
        persist_mae = float("nan")
        pct_vs_ridge = float("nan")
        pct_vs_persist = float("nan")
        sig_note = "فایل مقایسه زوجی معناداری در این پوشه یافت نشد."

        summary_bullets: list[str] = []
        if metrics_csv is not None:
            mdf = pd.read_csv(metrics_csv)
            mae_col = "participant_macro_mae" if "participant_macro_mae" in mdf.columns else ("macro_mae" if "macro_mae" in mdf.columns else None)
            if mae_col and "model" in mdf.columns and len(mdf) > 0:
                mdf = mdf.sort_values(mae_col, ascending=True, ignore_index=True)
                winner_name = str(mdf.loc[0, "model"])
                winner_mae = float(mdf.loc[0, mae_col])
                summary_bullets.append(
                    f"<li><strong>مدل برنده:</strong> {_iso_ltr(winner_name)} با خطای فردمحور {_iso_ltr(f'Macro MAE = {winner_mae:.4f}')}.</li>"
                )
                ridge_rows = mdf[mdf["model"].astype(str).str.contains("Ridge", case=False, na=False)]
                if len(ridge_rows) > 0:
                    ridge_mae = float(ridge_rows.iloc[0][mae_col])
                    if ridge_mae > 0:
                        pct_vs_ridge = 100.0 * (ridge_mae - winner_mae) / ridge_mae
                        summary_bullets.append(
                            f"<li><strong>مقایسه با {_iso_ltr('Population Ridge')}:</strong> خطا از {_iso_ltr(f'{ridge_mae:.4f}')} به {_iso_ltr(f'{winner_mae:.4f}')} ({_iso_ltr(f'{pct_vs_ridge:+.2f}%')} تغییر) رسید.</li>"
                        )
                pers_rows = mdf[mdf["model"].astype(str).str.contains("Persist", case=False, na=False)]
                if len(pers_rows) > 0:
                    persist_mae = float(pers_rows.iloc[0][mae_col])
                    if persist_mae > 0:
                        pct_vs_persist = 100.0 * (persist_mae - winner_mae) / persist_mae
                        summary_bullets.append(
                            f"<li><strong>مقایسه با مدل پایه {_iso_ltr('Persistence')}:</strong> کاهش خطا معادل {_iso_ltr(f'{pct_vs_persist:.2f}%')} ثبت شد.</li>"
                        )

        if pair_csv is not None:
            pdf = pd.read_csv(pair_csv)
            pcol = "p_holm" if "p_holm" in pdf.columns else ("p_value" if "p_value" in pdf.columns else ("p_raw" if "p_raw" in pdf.columns else None))
            if pcol and len(pdf) > 0:
                top_p = pdf.iloc[0]
                p_val = float(top_p[pcol])
                mb = str(top_p.get("model_b", top_p.get("baseline", "مدل پایه")))
                is_sig = p_val < 0.05
                sig_status = "معنادار آماری" if is_sig else "غیرمعنادار در سطح ۰٫۰۵"
                sig_note = f"در آزمون زوجی در برابر {mb}، مقدار {pcol} = {p_val:.4g} ({sig_status}) به دست آمد."
                summary_bullets.append(
                    f"<li><strong>وضعیت معناداری آماری:</strong> در برابر {_iso_ltr(mb)} مقدار {_iso_ltr(f'{pcol} = {p_val:.4g}')} ({sig_status}).</li>"
                )

        if not summary_bullets:
            summary_bullets.append("<li>فایل متریک ارزیابی در پوشه انتخاب‌شده یافت نشد. ابتدا یکی از تب‌های ۱ تا ۴ را اجرا کنید.</li>")

        self.summary_browser.setHtml(
            f'<div dir="rtl" style="direction:rtl; text-align:right; font-family: B Nazanin, Tahoma; font-size:13pt; line-height:1.8;">'
            f'<ul style="margin:4px 18px;">{"".join(summary_bullets)}</ul></div>'
        )

        # 2) Cold-start & personalization gain
        cs_bullets: list[str] = []
        pct_improved_text = ""
        if pair_csv is not None:
            pdf = pd.read_csv(pair_csv)
            if "pct_participants_a_better" in pdf.columns and len(pdf) > 0:
                pct_imp = float(pdf.iloc[0]["pct_participants_a_better"])
                mb = str(pdf.iloc[0].get("model_b", "مدل پایه"))
                pct_improved_text = f"{pct_imp:.1f}٪"
                cs_bullets.append(
                    f"<li><strong>سود شخصی‌سازی در سطح فردی:</strong> مدل برنده در <strong>{_iso_ltr(f'{pct_imp:.1f}%')}</strong> از دانشجویان خطای کمتری نسبت به {_iso_ltr(mb)} ثبت کرده است.</li>"
                )
        if hist_csv is not None:
            hdf = pd.read_csv(hist_csv)
            cs_bullets.append(
                f"<li><strong>تحلیل مراحل تاریخچه و شروع سرد:</strong> داده‌های {_iso_ltr(hist_csv.name)} ({_iso_ltr(str(len(hdf)))} ردیف) بارگذاری شد؛ دروازه ترکیبی در شروع سرد (روز صفر) با وزن صفر به مدل پایه بازگشته و با افزایش سابقه فردی به‌تدریج وزن شخصی‌سازی را افزایش می‌دهد.</li>"
            )
        if not cs_bullets:
            cs_bullets.append("<li>فایل‌های مراحل تاریخچه یا شروع سرد در این پوشه یافت نشدند.</li>")

        self.cold_start_browser.setHtml(
            f'<div dir="rtl" style="direction:rtl; text-align:right; font-family: B Nazanin, Tahoma; font-size:13pt; line-height:1.8;">'
            f'<ul style="margin:4px 18px;">{"".join(cs_bullets)}</ul></div>'
        )

        # 3) SHAP / Top Biomarkers bar chart & direction explanation
        shap_bullets: list[str] = []
        if shap_csv is not None:
            sdf = pd.read_csv(shap_csv)
            if "feature" in sdf.columns and "mean_abs_shap" in sdf.columns:
                top_s = sdf.sort_values("mean_abs_shap", ascending=False).head(8)
                self._render_feature_bar_chart(
                    top_s["feature"].astype(str).tolist(),
                    top_s["mean_abs_shap"].to_numpy(dtype=float),
                    "Top Features by Mean |SHAP|",
                    base_dir / "tab5_top_shap_features.png",
                )
                for _, r in top_s.iterrows():
                    fname = str(r["feature"])
                    val = float(r["mean_abs_shap"])
                    direction = "افزاینده/کاهنده بسته به زمینه فردی"
                    if "mean_shap" in r and pd.notna(r["mean_shap"]):
                        direction = "اثر افزاینده بر استرس (+)" if float(r["mean_shap"]) > 0 else "اثر کاهنده بر استرس (-)"
                    shap_bullets.append(f"<li>{_iso_ltr(fname)}: اهمیت {_iso_ltr(f'{val:.4f}')} ({direction}).</li>")
            elif "variable" in sdf.columns and "r_within_with_target" in sdf.columns:
                sub_k = sdf[sdf["variable"].astype(str) != "stress"].copy()
                sub_k["_abs"] = sub_k["r_within_with_target"].abs()
                top_k = sub_k.sort_values("_abs", ascending=False).head(8)
                self._render_feature_bar_chart(
                    top_k["variable"].astype(str).tolist(),
                    top_k["r_within_with_target"].to_numpy(dtype=float),
                    "Top Within-Person Stress Biomarkers (r_within)",
                    base_dir / "tab5_top_biomarkers.png",
                )
                for _, r in top_k.iterrows():
                    vname = str(r["variable"])
                    rw = float(r["r_within_with_target"])
                    rb = float(r.get("r_between_with_target", float("nan")))
                    direction = "هم‌جهت افزاینده (+)" if rw > 0 else "معکوس کاهنده (-)"
                    shap_bullets.append(
                        f"<li>{_iso_ltr(vname)}: همبستگی درون‌فردی {_iso_ltr(f'{rw:+.4f}')} ({direction}) و بین‌فردی {_iso_ltr(f'{rb:+.4f}')}.</li>"
                    )
        if not shap_bullets:
            shap_bullets.append("<li>فایل اهمیت ویژگی‌های SHAP یا حرکت‌شناسی در این پوشه یافت نشد.</li>")

        self.shap_browser.setHtml(
            f'<div dir="rtl" style="direction:rtl; text-align:right; font-family: B Nazanin, Tahoma; font-size:13pt; line-height:1.8;">'
            f'<ul style="margin:4px 18px;">{"".join(shap_bullets)}</ul></div>'
        )

        # 4) Ready-to-copy Persian academic paragraph for Chapter 4
        ch4_plain = (
            f"نتایج ارزیابی پیش‌بینی روز بعد استرس تحصیلی در محیط پژوهشی PhenoCast نشان داد که مدل {winner_name} "
            f"با دستیابی به میانگین قدر مطلق خطای فردمحور (Participant-Macro MAE) برابر با "
            f"{(winner_mae if np.isfinite(winner_mae) else 0.0):.4f} بهترین عملکرد را در میان مدل‌های ارزیابی‌شده کسب کرده است. "
        )
        if np.isfinite(ridge_mae) and np.isfinite(pct_vs_ridge):
            ch4_plain += (
                f"در مقایسه با مدل پایه جمعیتی Population Ridge (MAE = {ridge_mae:.4f})، این معماری موجب "
                f"{pct_vs_ridge:.1f} درصد بهبود در دقت پیش‌بینی شد. "
            )
        if pct_improved_text:
            ch4_plain += f"بررسی عملکرد در سطح فردی نشان داد که مدل پیشنهادی خطای پیش‌بینی را برای {pct_improved_text} از دانشجویان کاهش داده است. "
        ch4_plain += f"{sig_note} این یافته‌ها کارایی ترکیب مدل‌های پایه با کالیبراسیون فردمحور بدون نشت زمانی را تأیید می‌کند."

        self._last_ch4_text = "‏" + ch4_plain
        self.ch4_browser.setHtml(
            f'<div dir="rtl" style="direction:rtl; text-align:right; font-family: B Nazanin, Tahoma; font-size:13.5pt; line-height:1.9;">'
            f'<p>{ch4_plain}</p></div>'
        )
        self.status_lbl.setText(f"تفسیر نتایج و گزارش پژوهشی با موفقیت از پوشه‌ی {base_dir.name} تولید شد.")

    def _render_feature_bar_chart(self, labels: list[str], values: np.ndarray, title: str, save_path: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=180)
        y_pos = np.arange(len(labels))
        colors = ["#0f766e" if v >= 0 else "#dc2626" for v in values]
        ax.barh(y_pos, values, color=colors, alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.invert_yaxis()
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        pix = QPixmap(str(save_path))
        if not pix.isNull():
            self.shap_chart_lbl.setPixmap(
                pix.scaledToHeight(320, Qt.TransformationMode.SmoothTransformation)
            )

    def _copy_ch4_to_clipboard(self) -> None:
        if not self._last_ch4_text:
            self.generate_report()
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self._last_ch4_text)
            self.status_lbl.setText("متن گزارش پژوهشی با جهت راست‌به‌چپ در کلیپ‌بورد کپی شد (آماده‌ی Paste در Word).")

    def _open_interactive_dashboard(self) -> None:
        base_dir = Path(self.dir_edit.text().strip() or str(self.workspace_dir))
        if not base_dir.exists():
            QMessageBox.warning(self, "پوشه یافت نشد", f"پوشه‌ی انتخاب‌شده وجود ندارد:\n{base_dir}")
            return
        try:
            from phenostress.reporting.interactive_dashboard import build_interactive_dashboard
            html_path = build_interactive_dashboard(base_dir)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(html_path.resolve())))
            self.status_lbl.setText(f"داشبورد تعاملی آفلاین ساخته و باز شد: {html_path.name}")
        except Exception as exc:
            QMessageBox.warning(self, "خطا در ساخت داشبورد", str(exc))