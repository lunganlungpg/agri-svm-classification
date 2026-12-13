"""Tests for the SVM crop-condition classifier."""

import pandas as pd

from agrisvm.agri_svm_classification import FEATURE_COLS, TARGET_COL, run_svm_pipeline
from agrisvm.agri_svm_data import resolve_data_path


def test_sample_data_has_the_expected_columns():
    df = pd.read_csv(resolve_data_path())
    assert set(FEATURE_COLS + [TARGET_COL]) <= set(df.columns)
    assert df[TARGET_COL].nunique() >= 2


def test_pipeline_returns_a_working_model(capsys):
    res = run_svm_pipeline()
    assert set(res["cv_scores"]) == {
        "Linear Kernel", "RBF Kernel (Gaussian)", "Polynomial Kernel (deg=3)",
    }
    for scores in res["cv_scores"].values():
        assert 0 <= scores["accuracy"] <= 1 and 0 <= scores["f1_macro"] <= 1
    assert res["model"].kernel == "rbf"
    # Better than always guessing the most common class.
    df = pd.read_csv(resolve_data_path())
    baseline = df[TARGET_COL].value_counts(normalize=True).max()
    assert res["test_accuracy"] > baseline
    assert "Highest 5-fold macro F1" in capsys.readouterr().out


def test_cross_validation_scales_inside_each_fold(monkeypatch):
    """The scaler must be refit per fold, never on data the fold validates on."""
    import agrisvm.agri_svm_classification as mod

    seen = []
    real = mod.cross_validate

    def spy(estimator, X, *args, **kwargs):
        seen.append(estimator)
        return real(estimator, X, *args, **kwargs)

    monkeypatch.setattr(mod, "cross_validate", spy)
    run_svm_pipeline()
    assert seen and all(type(e).__name__ == "Pipeline" for e in seen)
