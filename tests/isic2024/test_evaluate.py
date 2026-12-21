import numpy as np
import pandas as pd

from yp_med_image_analysis.isic2024.evaluate import (fold_metrics, fold_pauc, metrics_with_ci, paired_deltas, patient_bootstrap,
                                                     verdict)
from yp_med_image_analysis.isic2024.tabular import seed_scores


def _scores(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    pat = rng.integers(0, 300, n)
    return y, pat, rng.normal(size=n) + 2.0 * y


def test_patient_bootstrap_draws_whole_patients():
    y, pat, _ = _scores()
    sizes = pd.Series(pat).value_counts()
    for d in patient_bootstrap(pat, y, n_boot=20):
        counts = pd.Series(pat[d]).value_counts()
        assert (counts % sizes.loc[counts.index] == 0).all()           # пациент входит целиком (кратно числу его строк)


def test_fold_metrics_common_threshold_and_folds():
    y, _, s = _scores()
    fold = np.arange(len(y)) % 5
    m, thr = fold_metrics(y, fold, s)
    assert list(m.index) == [0, 1, 2, 3, 4] and (m.threshold == thr).all()
    assert len(fold_pauc(y, fold, s)) == 5


def test_identical_scores_give_zero_delta_and_ci():
    y, pat, s = _scores()
    draws = patient_bootstrap(pat, y, n_boot=15)
    d = paired_deltas(y, {"a": s, "b": s.copy()}, [("a", "b")], draws)
    assert (d.delta == 0).all() and (d.ci_low == 0).all() and (d.ci_high == 0).all()
    t = metrics_with_ci(y, {"a": s}, {"a": 0.0}, draws, log=lambda *_: None)
    assert {"pauc", "roc_auc", "pr_auc", "sens@spec95", "f1", "sensitivity"} <= set(t.metric)


def test_verdict_rule():
    assert verdict(0.01, 0.002) == "подтверждено"
    assert verdict(0.01, -0.002) == "возможно"
    assert verdict(-0.001, -0.01) == "не подтверждено"


def test_seed_scores_shapes_and_nan_on_test_rows():
    rng = np.random.default_rng(1)
    n = 2500
    y = (rng.random(n) < 0.12).astype(int)
    X = pd.DataFrame({"a": rng.normal(size=n) + 1.5 * y, "b": rng.normal(size=n)})
    fold = rng.integers(-1, 5, n)
    te = np.flatnonzero(fold == -1)
    oof, tst = seed_scores(X, y, fold, {"n_estimators": 10, "min_child_samples": 5}, 1.0, seeds=2, n_jobs=2, test_idx=te)
    assert np.isnan(oof[te]).all() and np.isfinite(oof[fold >= 0]).all() and tst.shape == (len(te),)
