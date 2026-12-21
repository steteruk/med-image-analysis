import pandas as pd

from yp_med_image_analysis.isic2024.data import LEAKY_COLS, NON_FEATURE_COLS, feature_columns


def test_feature_columns_exclude_leaks_and_service_cols():
    cols = ["isic_id", "target", "lesion_id", "iddx_1", "mel_thick_mm", "tbp_lv_dnn_lesion_confidence",
            "attribution", "image_type", "age_approx", "tbp_lv_H", "patient_id"]
    feats = feature_columns(pd.DataFrame(columns=cols))
    assert not set(feats) & (set(LEAKY_COLS) | set(NON_FEATURE_COLS))
    assert {"age_approx", "tbp_lv_H"} <= set(feats)
