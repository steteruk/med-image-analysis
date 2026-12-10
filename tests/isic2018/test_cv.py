import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from yp_med_image_analysis.isic2018.cv import check_no_leak, make_splits, split_report


def _df(n=200):
    return pd.DataFrame({"image_id": [f"ISIC_{i:07d}" for i in range(n)]})


def test_splits_proportions_deterministic_and_disjoint():
    df = _df()
    s1, s2 = make_splits(df), make_splits(df)
    assert s1.equals(s2)
    assert not s1.equals(make_splits(df, seed=1))
    check_no_leak(df, s1)
    assert s1.value_counts().to_dict() == {"train": 140, "val": 30, "test": 30}
    assert split_report(df, s1)["share_%"].tolist() == [70.0, 15.0, 15.0]


def test_splits_reproduce_original_notebook_recipe():
    """70/15/15 тем же train_test_split(random_state=42), что был в исходном ML.ipynb."""
    df = _df(2594)
    train, temp = train_test_split(df, test_size=0.3, random_state=42)
    val, test = train_test_split(temp, test_size=0.5, random_state=42)
    s = make_splits(df)
    assert set(s[s == "train"].index) == set(train.index)
    assert set(s[s == "val"].index) == set(val.index)
    assert set(s[s == "test"].index) == set(test.index)


def test_check_no_leak_catches_problems():
    df = _df(10)
    with pytest.raises(AssertionError):
        check_no_leak(pd.concat([df, df.iloc[:1]], ignore_index=True), pd.Series(["train"] * 11))
    with pytest.raises(AssertionError):
        check_no_leak(df, pd.Series([None] * 10))
