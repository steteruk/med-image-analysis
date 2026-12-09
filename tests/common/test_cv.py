import numpy as np
import pandas as pd
import pytest

from yp_med_image_analysis.common.cv import HOLDOUT, check_no_leak, make_group_splits

def _toy():
    rng = np.random.default_rng(0)
    n_pat = 300
    pat = rng.integers(0, n_pat, 20_000)
    risky = rng.random(n_pat) < 0.3
    y = (rng.random(len(pat)) < np.where(risky[pat], 0.01, 0.0005)).astype(int)
    return pd.DataFrame({"isic_id": range(len(pat)), "patient_id": pat, "target": y})


def test_splits_group_disjoint_and_deterministic():
    df = _toy()
    f1, f2 = make_group_splits(df, 'target', 'patient_id'), make_group_splits(df, 'target', 'patient_id')
    assert f1.equals(f2)
    check_no_leak(df, f1, 'patient_id')
    assert set(f1.unique()) == {HOLDOUT, 0, 1, 2, 3, 4}
    assert (f1 == HOLDOUT).mean() == pytest.approx(0.20, abs=0.05)
