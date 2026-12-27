from pathlib import Path
import cv2
import numpy as np

SAMPLES_DIR = Path("samples")
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def make_skin(h: int = 300, w: int = 300, color: tuple[int, int, int] = (195, 215, 230)) -> np.ndarray:
    """Generate synthetic skin background with dermoscopy illumination and subtle texture."""
    skin = np.full((h, w, 3), color, dtype=np.uint8)
    noise = np.random.normal(0, 3, (h, w, 3)).astype(np.int16)
    return np.clip(skin.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def generate_samples() -> None:
    # 1. Benign Nevus: regular, symmetrical light brown pigment network
    img1 = make_skin()
    cv2.ellipse(img1, (150, 150), (48, 38), 20, 0, 360, (70, 110, 150), -1)
    cv2.ellipse(img1, (150, 150), (32, 24), 20, 0, 360, (45, 80, 115), -1)
    img1 = cv2.GaussianBlur(img1, (7, 7), 2)
    cv2.imwrite(str(SAMPLES_DIR / "isic_test_01_benign_nevus.jpg"), img1)

    # 2. Malignant Melanoma: asymmetrical, notched border, dark brown/black color variation
    img2 = make_skin(color=(185, 205, 225))
    pts = np.array(
        [[100, 85], [175, 75], [220, 120], [200, 190], [165, 225], [115, 215], [75, 160], [70, 110]],
        np.int32,
    )
    cv2.fillPoly(img2, [pts], (25, 40, 60))
    cv2.circle(img2, (135, 145), 32, (15, 20, 30), -1)
    cv2.circle(img2, (170, 110), 20, (45, 70, 95), -1)
    img2 = cv2.GaussianBlur(img2, (9, 9), 3)
    cv2.imwrite(str(SAMPLES_DIR / "isic_test_02_melanoma.jpg"), img2)

    # 3. Dysplastic Nevus: atypical nevus, moderate pigment variegation
    img3 = make_skin()
    pts3 = np.array([[110, 100], [185, 95], [195, 160], [150, 200], [100, 180], [90, 130]], np.int32)
    cv2.fillPoly(img3, [pts3], (55, 90, 135))
    cv2.circle(img3, (145, 145), 22, (40, 65, 100), -1)
    img3 = cv2.GaussianBlur(img3, (7, 7), 2)
    cv2.imwrite(str(SAMPLES_DIR / "isic_test_03_dysplastic_nevus.jpg"), img3)

    # 4. Basal Cell Carcinoma (BCC): translucent pink/pearly nodule with arborizing vessels
    img4 = make_skin(color=(200, 215, 225))
    cv2.ellipse(img4, (150, 150), (52, 42), -15, 0, 360, (140, 150, 205), -1)
    cv2.ellipse(img4, (150, 150), (32, 26), -15, 0, 360, (115, 125, 180), -1)
    cv2.polylines(
        img4,
        [np.array([[130, 140], [145, 150], [160, 142], [175, 155]])],
        False,
        (70, 70, 160),
        2,
    )
    img4 = cv2.GaussianBlur(img4, (5, 5), 1.5)
    cv2.imwrite(str(SAMPLES_DIR / "isic_test_04_basal_cell_carcinoma.jpg"), img4)

    print("Successfully generated 4 realistic test samples in samples/:")
    for f in sorted(SAMPLES_DIR.glob("*.jpg")):
        print(f" - {f.name} ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    generate_samples()
