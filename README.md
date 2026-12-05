# 🌱 Support Vector Machines (SVM) for Agricultural Classification

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![R 4.0+](https://img.shields.io/badge/R-%3E%3D4.0-276DC3.svg)](https://www.r-project.org/)
[![Plotly Interactive](https://img.shields.io/badge/Plotly-Interactive%20Dashboard-3F4F75.svg)](plots/interactive_dashboard.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE.md)
[![GitHub Package](https://img.shields.io/badge/ghcr.io-agri--svm--classification-2496ED.svg?logo=docker&logoColor=white)](https://github.com/lunganlungpg/agri-svm-classification/pkgs/container/agri-svm-classification)
[![Algorithm Visualiser](https://img.shields.io/badge/Algorithm%20Visualiser-live-0b7a55.svg)](https://lunganlungpg.github.io/agri-svm-classification/)

An open reference repository providing complete implementations, diagnostic figures, interactive **Plotly** dashboards, and tutorials for **Support Vector Machine (SVM)** classification in precision agriculture and crop phenomics.

---

## 📈 Visual Highlights & Model Diagnostics

### 1. Decision Boundaries & Support Vector Margins (Linear vs. RBF Kernel)
Comparison of linear and non-linear Radial Basis Function (RBF) kernel boundaries on standardized NDVI vs. Canopy Temperature, highlighting critical **Support Vectors** ($n$ points on margin boundaries):

![SVM Decision Boundaries](plots/svm_decision_boundaries.png)

### 2. Normalized Confusion Matrix Heatmap
Evaluating classification accuracy across Healthy, Nutrient Deficiency, and Fungal Blight conditions:

![Confusion Matrix](plots/confusion_matrix.png)

### 3. Hyperparameter Optimization Grid ($C$ vs. $\gamma$)
5-fold cross-validation accuracy surface across regularization penalty ($C$) and RBF kernel bandwidth ($\gamma$):

![Hyperparameter Grid Search](plots/hyperparameter_gridsearch.png)

### 4. Multiclass One-vs-Rest (OvR) ROC Curves
Receiver Operating Characteristic curves with Area Under Curve (AUC) metrics for each crop condition:

![ROC Curves](plots/roc_ovr_curves.png)

---

## 🧮 SVM Algorithm Visualiser

### [▶ Open the visualiser](https://lunganlungpg.github.io/agri-svm-classification/)

Watch the SVM train on the real phenomics data, step by step, in your browser:

- **SMO, live**: the three one-vs-one sub-problems that `SVC` solves for three classes, with the working pair, support vectors, α weights and each sub-problem's KKT gap updating every frame.
- **Reactive controls**: any two features, linear / RBF / polynomial kernel, $C$, $\gamma$, degree, train/test split. Every change retrains immediately; decision regions, train and test accuracy, and the test confusion matrix follow.
- **$C \times \gamma$ grid search**: 5-fold stratified cross-validation rerun in the browser on the training split; click a cell to train with it.

The solver is a from-scratch SMO with LIBSVM's update and voting rules. On the default settings it gives the same test predictions as scikit-learn's `SVC`. Source: [`docs/index.html`](docs/index.html) (single self-contained file; open it locally or via GitHub Pages).

---

## 🌐 Interactive Dashboards (Plotly HTML)

Explore the models interactively in any web browser:

1. **[Interactive Phenomics Dashboard](plots/interactive_dashboard.html)**:
   - Dynamic confusion matrix with hover counts and percentages.
   - Precision, Recall, and F1-score comparisons per class.
   - Interactive 2D scatter plot with condition filters.
   - Chlorophyll SPAD distribution box plots.
2. **[Interactive 3D Phenomics Space](plots/interactive_3d_scatter.html)**:
   - Rotatable 3D scatter plot of NDVI, Canopy Temperature, and SPAD Chlorophyll.

---

## 📁 Repository Structure

```text
├── data/
│   └── crop_disease_phenomics.csv    # 360 field observations across 3 crop health conditions
├── notebooks/
│   └── agri_svm_walkthrough.ipynb    # Step-by-step interactive tutorial notebook
├── plots/
│   ├── svm_decision_boundaries.png   # Linear vs RBF decision boundaries with support vectors
│   ├── confusion_matrix.png          # Normalized confusion matrix heatmap
│   ├── hyperparameter_gridsearch.png # C vs Gamma cross-validation accuracy heatmap
│   ├── roc_ovr_curves.png            # Multiclass One-vs-Rest ROC curves
│   ├── interactive_dashboard.html    # Standalone interactive Plotly dashboard
│   └── interactive_3d_scatter.html   # Rotatable 3D phenomic feature space
├── docs/
│   └── index.html                    # Interactive algorithm visualiser (GitHub Pages)
├── python/
│   ├── __init__.py                   # Public API of the `agrisvm` Python package
│   ├── cli.py                        # `agri-svm` command-line tool
│   ├── agri_svm_data.py              # Locates sample data / output folders
│   ├── agri_svm_classification.py    # Core SVM pipeline with cross-validation and diagnostics
│   ├── generate_plots.py             # Script to regenerate static 300 DPI figures
│   └── generate_interactive_plots.py # Script to rebuild interactive Plotly HTMLs
├── R/
│   └── agri_svm_classification.R     # R package `agrisvm` (also runnable as a script)
├── man/                              # R help pages (generated by roxygen2)
├── DESCRIPTION, NAMESPACE            # R package metadata
├── pyproject.toml                    # Python package `agrisvm` (source in python/)
├── Dockerfile                        # Container image published to ghcr.io
├── .github/workflows/                # Builds & publishes the packages
├── requirements.txt                  # Python dependencies
└── README.md
```

---

## 📦 Install as a Package

The code is published three ways, so you can use it without cloning the repo.

| Language | Install | Use |
| :-- | :-- | :-- |
| **Python** (≥3.8) | `pip install "git+https://github.com/lunganlungpg/agri-svm-classification.git"` | `import agrisvm` or `agri-svm --help` |
| **R** (≥4.0) | `remotes::install_github("lunganlungpg/agri-svm-classification")` | `library(agrisvm)` |
| **Docker** (Python + R) | `docker pull ghcr.io/lunganlungpg/agri-svm-classification:latest` | `docker run --rm ghcr.io/lunganlungpg/agri-svm-classification` |

### Python API

```python
import agrisvm

df = agrisvm.load_sample_data()                  # 360 observations, 3 conditions
result = agrisvm.run_svm_pipeline()              # or run_svm_pipeline("my_field.csv")
result["model"], result["test_accuracy"]         # fitted RBF SVC + accuracy
agrisvm.generate_all_plots(output_dir="figures")         # 300 DPI PNGs
agrisvm.build_interactive_visuals(output_dir="figures")  # Plotly HTML
```

Command line equivalents: `agri-svm classify [--data FILE]`, `agri-svm plots --out DIR`, `agri-svm interactive --out DIR`.

### R API

```r
library(agrisvm)
df  <- svm_load_sample_data()                 # sample dataset (local copy or GitHub)
fit <- svm_fit_classifier(df, cost = 2, gamma = 0.2)
fit$confusion; fit$accuracy
svm_run_pipeline()                            # prints summary + confusion matrix
```

### Docker image (GitHub Packages)

```bash
# Python pipeline (default command)
docker run --rm ghcr.io/lunganlungpg/agri-svm-classification
# R pipeline
docker run --rm ghcr.io/lunganlungpg/agri-svm-classification Rscript -e 'agrisvm::svm_run_pipeline()'
# Write figures to ./out on your machine
docker run --rm -v "$PWD/out:/opt/agri-svm/plots" ghcr.io/lunganlungpg/agri-svm-classification agri-svm plots
```

The image is rebuilt and pushed by [`.github/workflows/publish-packages.yml`](.github/workflows/publish-packages.yml) on every push to `main` (tag `latest`) and on `vX.Y.Z` tags.

> When installed with pip or `install_github`, the sample CSV is read from `./data/` if it exists, otherwise downloaded from this repository. Pass your own file to use your data.

---

## 🚀 Quickstart

### 1. Python Setup
```bash
git clone https://github.com/lunganlungpg/agri-svm-classification.git
cd agri-svm-classification
pip install -r requirements.txt
```

### 2. Run the Core SVM Pipeline
```bash
python python/agri_svm_classification.py
```

### 3. Generate All Visualizations & Dashboards
```bash
# Render static 300 DPI figures
python python/generate_plots.py

# Build interactive Plotly dashboards
python python/generate_interactive_plots.py
```

### 4. Run the R Pipeline
```bash
Rscript R/agri_svm_classification.R
```

---

## 📊 Dataset Fields (`crop_disease_phenomics.csv`)
- `ndvi`: Normalized Difference Vegetation Index (canopy greenness and vigor).
- `ndre`: Normalized Difference Red Edge Index (early chlorophyll stress indicator).
- `canopy_temp_c`: Thermal infrared canopy temperature ($^\circ\text{C}$).
- `chlorophyll_spad`: Soil-Plant Analyses Development (SPAD) chlorophyll index.
- `leaf_moisture_pct`: Relative leaf water content percentage.
- `condition`: Target classification label (`Healthy`, `Nutrient_Deficiency`, `Fungal_Blight`).

---

## 📄 License
Released under the [MIT License](LICENSE.md).
