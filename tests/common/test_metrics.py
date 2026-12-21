import numpy as np
import pytest

from yp_med_image_analysis.common.metrics import pauc_above_tpr


def test_pauc_perfect_is_0_2():
    y = np.r_[np.zeros(1000), np.ones(50)]
    assert pauc_above_tpr(y, y) == pytest.approx(0.2)


def test_pauc_inverted_is_zero():
    y = np.r_[np.zeros(1000), np.ones(50)]
    assert pauc_above_tpr(y, -y) == pytest.approx(0.0, abs=1e-9)


def test_pauc_random_is_about_0_02():
    rng = np.random.default_rng(0)
    y = (rng.random(200_000) < 0.01).astype(int)
    assert pauc_above_tpr(y, rng.random(len(y))) == pytest.approx(0.02, abs=0.006)


def test_pauc_matches_official_kaggle_implementation():
    from bisect import bisect_left
    from sklearn.metrics import auc, roc_curve

    def official(y, p, min_tpr=0.8):
        v_gt, v_pred = abs(y - 1), -1.0 * p
        max_fpr = abs(1 - min_tpr)
        fpr, tpr, _ = roc_curve(v_gt, v_pred)
        stop = bisect_left(fpr, max_fpr)
        x, yy = [fpr[stop - 1], fpr[stop]], [tpr[stop - 1], tpr[stop]]
        tpr = np.append(tpr[:stop], np.interp(max_fpr, x, yy))
        fpr = np.append(fpr[:stop], max_fpr)
        return auc(fpr, tpr)

    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.05).astype(int)
    p = rng.random(5000) + 0.4 * y
    assert pauc_above_tpr(y, p) == pytest.approx(official(y, p))


def test_report_weights_restore_prevalence():
    from yp_med_image_analysis.common.metrics import report
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(100_000), np.ones(100)].astype(int)
    s = np.r_[rng.normal(0, 1, 100_000), rng.normal(2, 1, 100)]
    full = report(y, s)
    keep = np.r_[rng.random(100_000) < 0.05, np.ones(100, bool)]
    w = np.where(y[keep] == 0, 20.0, 1.0)
    sub_w = report(y[keep], s[keep], sample_weight=w)
    sub_nw = report(y[keep], s[keep])
    assert abs(sub_w["roc_auc"] - full["roc_auc"]) < 0.03
    assert abs(sub_w["f1"] - full["f1"]) < abs(sub_nw["f1"] - full["f1"])  # без весов F1 сильно завышен
