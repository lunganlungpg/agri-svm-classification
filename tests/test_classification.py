"""Tests for the SVM crop-condition classifier."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

from agrisvm.agri_svm_classification import FEATURE_COLS, TARGET_COL, run_svm_pipeline
from agrisvm.agri_svm_data import resolve_data_path
from agrisvm.generate_interactive_plots import build_interactive_visuals
from agrisvm.generate_plots import generate_all_plots, plt

matplotlib.use("Agg")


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


def coloured_share(path):
    """Share of the picture that is neither white, grey nor black."""
    rgb = plt.imread(path)[..., :3]
    return float(np.mean(np.ptp(rgb, axis=2) > 0.1))


@pytest.mark.parametrize("n_classes", [2, 3, 5])
def test_every_figure_shows_data(tmp_path, n_classes):
    """The grid search figure was once saved a second time, empty, over the good one."""
    df = pd.read_csv(resolve_data_path())
    if n_classes != 3:
        extra = np.random.default_rng(0).integers(0, n_classes, len(df))
        df[TARGET_COL] = [f"class {i}" for i in extra]
    df.to_csv(tmp_path / "field.csv", index=False)
    generate_all_plots(tmp_path / "field.csv", tmp_path)
    build_interactive_visuals(tmp_path / "field.csv", tmp_path)
    for name in ("svm_decision_boundaries", "confusion_matrix", "hyperparameter_gridsearch"):
        assert coloured_share(tmp_path / f"{name}.png") > 0.1, name
    assert coloured_share(tmp_path / "roc_ovr_curves.png") > 0.005
