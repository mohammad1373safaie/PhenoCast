<div align="right">

**Language:** **English** | [فارسی (Persian)](README.fa.md)

</div>

# PhenoCast — Digital Phenotyping & Psychological Forecasting

**PhenoCast** is an open-source, 100% offline Python/PySide6 desktop and programmatic research platform for interpretable, cold-start-resilient longitudinal psychological forecasting. Alongside its 19-phase modular software ecosystem, PhenoCast implements the model-agnostic **Weighted Geometric Hybrid Gate**—operationalizing dynamic Empirical Bayes shrinkage with an exact zero-veto fallback during cold-start and complete sensor outages.

## Key Capabilities

- **Strictly Causal Feature Engineering (`feature++`) & `N × L × 2F` Tensors:** Prevents temporal data leakage (`≤ t`), enforces a `< 0.25 → NaN` sensor coverage guard, and encodes explicit binary missingness masks for `Compact LSTM` and `Compact Temporal Transformer` sequence backbones.
- **Weighted Geometric Hybrid Gate:** Dynamically blends a population backbone (`Ridge`, `HistGBDT`, `Compact LSTM`, or `Compact Temporal Transformer`) with a strictly causal individual residual branch using history sufficiency (`H`), one-sided error reliability (`R_eff`), and 7-day sensor quality (`Q`).
- **Rigorous Nonparametric Inference & Cold-Start Break-Even:** Participant-level cluster bootstrap (`B = 2,000`), paired Wilcoxon signed-rank tests with Holm–Bonferroni correction, 5-fold unseen-participant cold-start validation, and Personalization Break-Even Curves.
- **Explainable AI & Clinical Utility:** Exact Shapley attribution (`Exact SHAP`, additivity error `< 10^-7`) and Signal Detection Theory (`SDT` / `ROC–AUC`, sensitivity `d'`, criterion shift `c`, and FP/FN error reduction).
- **100% Offline Bilingual Desktop Platform:** 6 live-bilingual GUI tabs (`FA` RTL ↔ `EN` LTR), WCAG-compliant Dark/Light themes, Guided 5-Stage Workflow Stepper with cross-tab Auto-Handoff, and a 100% offline interactive Plotly research dashboard.
- **Test-Driven Verification:** 63/63 automated `pytest` checks validating causality, orthogonality, zero-veto fallback, SHAP additivity, statistical inference, and UI integration.

## System Requirements

- **OS:** Windows 10/11, macOS, or Linux
- **Python:** 3.10 or higher *(automatically installed by `Install_PhenoCast.bat` on Windows, or not required when using the prebuilt Release binary)*
- **Hardware:** Standard multi-core CPU, ≥ 8 GB RAM (no GPU or internet connection required during execution)

## Installation & Quick Start

### Option A — Prebuilt Windows Executable (No Python Required)
For researchers who prefer zero setup:
1. Open the [**Releases**](https://github.com/mohammad1373safaie/PhenoCast/releases) page and download `PhenoCast_v1.0.0_Windows.zip`.
2. Extract the archive and double-click **`PhenoCast.exe`**.

### Option B — One-Click Windows Auto-Installer (Recommended for Source Code)
1. Download or clone this repository.
2. Double-click **`Install_PhenoCast.bat`**.
   - Automatically checks for Python 3.10+; if missing, installs Python 3.11 automatically.
   - Creates an isolated `.venv`, installs all dependencies from `requirements.txt`, and launches **PhenoCast**.

### Option C — Manual Python Installation (Windows / macOS / Linux)

```bash
# 1. Clone the repository
git clone https://github.com/mohammad1373safaie/PhenoCast.git
cd PhenoCast

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full automated verification suite (63 tests)
pytest -q

# 5. Launch the PhenoCast desktop GUI
python run_phenocast.py
```

## Public Benchmark Datasets

Third-party raw datasets are **not** bundled in this repository. To reproduce the dual-cohort benchmarks reported in the companion manuscript, download the public de-identified datasets directly from their official archives:

1. **Dartmouth College Experience Study (Nepal et al., 2024):** https://www.kaggle.com/datasets/subigyanepal/college-experience-dataset
2. **Classic StudentLife Dataset (Wang et al., 2014):** https://studentlife.cs.dartmouth.edu/dataset

## Citation

If you use **PhenoCast** or the **Weighted Geometric Hybrid Gate** in your research, please cite the software via `CITATION.cff` or the companion manuscript:

> Safaei Asadabad, M., Jokar, B., & Khounjoush, F. (2026). *PhenoCast: An Open-Source Digital Phenotyping Platform and Weighted Geometric Hybrid Gate for Interpretable, Cold-Start-Resilient Psychological Forecasting* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/[Insert Zenodo v1.0.0 DOI]

## License

Released under the **MIT License**. See `LICENSE` for full details.
