"""
agri_svm_classification.py
--------------------------
Support Vector Machine (SVM) pipeline for agricultural crop health and
stress classification using spectral and phenomic indicators.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

try:  # imported as part of the installed ``agrisvm`` package
    from .agri_svm_data import resolve_data_path
except ImportError:  # run directly as ``python python/agri_svm_classification.py``
    from agri_svm_data import resolve_data_path

#: Spectral / phenomic predictors and the class label column.
FEATURE_COLS = ["ndvi", "ndre", "canopy_temp_c", "chlorophyll_spad", "leaf_moisture_pct"]
TARGET_COL = "condition"


def run_svm_pipeline(data_path: str | None = None) -> dict:
    """Compare SVM kernels with 5-fold CV, then evaluate the RBF SVM on a test split.

    Parameters
    ----------
    data_path:
        CSV with the :data:`FEATURE_COLS` and :data:`TARGET_COL` columns.
        Defaults to the bundled sample dataset.

    Returns
    -------
    dict
        ``{"model": fitted SVC, "scaler": StandardScaler, "test_accuracy": float,
        "cv_scores": {kernel_name: {...}}}`` so results can be reused in code.
    """
    df = pd.read_csv(resolve_data_path(data_path))
    feature_cols = FEATURE_COLS
    target_col = TARGET_COL

    X = df[feature_cols].values
    y = df[target_col].values

    # Train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Feature Scaling is critical for distance-based SVM margin optimization
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Compare Kernel Formulations
    kernels = {
        "Linear Kernel": SVC(kernel="linear", C=1.0, random_state=42),
        "RBF Kernel (Gaussian)": SVC(kernel="rbf", C=2.0, gamma="scale", random_state=42),
        "Polynomial Kernel (deg=3)": SVC(kernel="poly", degree=3, C=1.0, random_state=42)
    }

    print("=" * 70)
    print("Agricultural Crop Condition Classification: SVM Kernel Comparison")
    print("=" * 70)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = {}

    for name, model in kernels.items():
        # Scale inside each fold: fitting the scaler on the whole training set
        # first would leak the validation fold's mean and spread into training.
        scores = cross_validate(
            make_pipeline(StandardScaler(), model), X_train, y_train, cv=cv,
            scoring=["accuracy", "f1_macro"]
        )
        cv_scores[name] = {
            "accuracy": scores["test_accuracy"].mean(),
            "f1_macro": scores["test_f1_macro"].mean(),
        }
        print(f"\nModel: {name}")
        print(f"  - 5-Fold Mean Accuracy: {scores['test_accuracy'].mean():.4f} (±{scores['test_accuracy'].std():.4f})")
        print(f"  - 5-Fold Macro F1:     {scores['test_f1_macro'].mean():.4f} (±{scores['test_f1_macro'].std():.4f})")

    best_cv = max(cv_scores, key=lambda k: cv_scores[k]["f1_macro"])
    print(f"\nHighest 5-fold macro F1: {best_cv}")

    # Fit the RBF SVM (the kernel the plots and docs explore) on the training
    # set and evaluate it once on the held-out test set
    best_svm = kernels["RBF Kernel (Gaussian)"]
    best_svm.fit(X_train_scaled, y_train)
    test_preds = best_svm.predict(X_test_scaled)

    print("\n" + "=" * 70)
    print("Held-Out Test Set Performance (RBF Kernel SVM):")
    print("=" * 70)
    print(f"Overall Test Accuracy: {accuracy_score(y_test, test_preds) * 100:.2f}%\n")
    print(classification_report(y_test, test_preds))

    # Support Vector Diagnostics
    print("Support Vector Analysis:")
    print(f"  - Total Support Vectors: {len(best_svm.support_)} out of {len(X_train)} training points")
    print(f"  - Support Vector Ratio:  {len(best_svm.support_) / len(X_train) * 100:.2f}%")
    for cls_name, count in zip(best_svm.classes_, best_svm.n_support_):
        print(f"    * Class '{cls_name}': {count} support vectors")

    return {
        "model": best_svm,
        "scaler": scaler,
        "test_accuracy": accuracy_score(y_test, test_preds),
        "cv_scores": cv_scores,
    }


if __name__ == "__main__":
    run_svm_pipeline()
