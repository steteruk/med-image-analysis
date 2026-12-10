import cv2
import numpy as np

from yp_med_image_analysis.isic2018 import data


def _make_dataset(base, n=4, nested=True):
    sub_i = base / "ISIC2018_Task1-2_Training_Input"
    sub_m = base / "ISIC2018_Task1_Training_GroundTruth"
    if nested:  # так кладёт Kaggle
        sub_i, sub_m = sub_i / sub_i.name, sub_m / sub_m.name
    sub_i.mkdir(parents=True); sub_m.mkdir(parents=True)
    for i in range(n):
        h, w = 60 + 10 * i, 80
        img = np.full((h, w, 3), 100, np.uint8)
        mask = np.zeros((h, w), np.uint8); mask[10:40, 20:60] = 255
        cv2.imwrite(str(sub_i / f"ISIC_{i:07d}.jpg"), img)
        cv2.imwrite(str(sub_m / f"ISIC_{i:07d}_segmentation.png"), mask)
    cv2.imwrite(str(sub_i / "ISIC_9999999.jpg"), img)  # снимок без маски


def test_find_dirs_index_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path / "processed")
    _make_dataset(tmp_path / "raw", n=4)
    img_dir, mask_dir = data.find_dataset_dirs()
    assert img_dir.name.endswith("Training_Input") and mask_dir.name.endswith("Training_GroundTruth")
    idx = data.load_index()
    assert idx[data.ID].tolist() == [f"ISIC_{i:07d}" for i in range(4)]  # без маски отброшен, порядок по id

    ids, images, masks = data.load_arrays(32, log=lambda s: None)
    assert ids == idx[data.ID].tolist()
    assert images.shape == (4, 32, 32, 3) and masks.shape == (4, 32, 32)
    assert set(np.unique(masks)) == {0, 1} and 0.1 < masks.mean() < 0.6

    f_img = data.cache_paths(32)[0]
    t = f_img.stat().st_mtime_ns
    data.load_arrays(32, log=lambda s: None)
    assert f_img.stat().st_mtime_ns == t  # кэш переиспользуется
    # набор снимков изменился -> кэш пересобирается
    cv2.imwrite(str(img_dir / "ISIC_0000010.jpg"), np.zeros((50, 50, 3), np.uint8))
    cv2.imwrite(str(mask_dir / "ISIC_0000010_segmentation.png"), np.zeros((50, 50), np.uint8))
    ids2, images2, _ = data.load_arrays(32, log=lambda s: None)
    assert len(ids2) == 5 and images2.shape[0] == 5


def test_missing_dataset_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    try:
        data.find_dataset_dirs()
    except FileNotFoundError as e:
        assert "Training_Input" in str(e)
    else:
        raise AssertionError("ожидалась FileNotFoundError")
