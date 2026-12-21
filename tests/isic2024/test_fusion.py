import numpy as np

from yp_med_image_analysis.isic2024.fusion import blend_cv, blend_test, logit, lr_stack


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    tab = 1 / (1 + np.exp(-(rng.normal(size=n) + 1.5 * y - 1)))
    img = rng.normal(size=n) + 1.0 * y
    return y, tab, img, np.arange(n) % 5


def test_logit_finite_on_extremes():
    assert np.isfinite(logit(np.array([0.0, 1.0, 0.5]))).all()


def test_blend_cv_ranks_within_fold():
    tab, img, fold = np.array([1, 2, 3, 10, 20, 30.0]), np.array([3, 2, 1, 30, 20, 10.0]), np.array([0, 0, 0, 1, 1, 1])
    b = blend_cv(tab, img, fold)
    assert np.allclose(b, [2 / 3, 2 / 3, 2 / 3, 2 / 3, 2 / 3, 2 / 3])  # ранги тех же значений в каждом фолде -> одинаковы
    assert np.allclose(blend_test(tab, img)[:3], blend_test(tab, img)[:3])
    assert ((b > 0) & (b <= 1)).all()


def test_lr_stack_oof_and_test():
    y, tab, img, fold = _data()
    oof, W, te = lr_stack(tab[:480], img[:480], y[:480], fold[:480], tab[480:], img[480:])
    assert oof.shape == (480,) and np.isfinite(oof).all()
    assert W.shape == (5, 2) and (W > 0).all()                       # оба входа несут сигнал -> веса положительные
    assert te.shape == (120,) and np.isfinite(te).all()
    _, _, none = lr_stack(tab[:480], img[:480], y[:480], fold[:480])
    assert none is None
