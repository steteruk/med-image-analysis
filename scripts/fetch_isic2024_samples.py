"""Download curated real ISIC 2024 Challenge (Collection 390) test samples via ISIC Archive API v2.

Saves original JPEG crops and builds samples/test_cases.json with real clinical metadata,
attributions, and open licenses (CC-BY).

Usage:
    uv run python scripts/fetch_isic2024_samples.py
"""

import json
from pathlib import Path
from typing import Any

import requests

SAMPLES_DIR = Path("samples")
API_BASE = "https://api.isic-archive.com/api/v2/images"

# Curated balanced set of real ISIC 2024 (SLICE-3D) cases: 3 benign + 3 malignant
CURATED_CASES: list[dict[str, str]] = [
    {
        "isic_id": "ISIC_1894331",
        "filename": "isic_test_01_benign_nevus.jpg",
        "label_ru": "Доброкачественный меланоцитарный невус",
    },
    {
        "isic_id": "ISIC_0330452",
        "filename": "isic_test_02_melanoma.jpg",
        "label_ru": "Инвазивная меланома (гистология)",
    },
    {
        "isic_id": "ISIC_4286685",
        "filename": "isic_test_03_seborrheic_keratosis.jpg",
        "label_ru": "Себорейный кератоз",
    },
    {
        "isic_id": "ISIC_0848536",
        "filename": "isic_test_04_basal_cell_carcinoma.jpg",
        "label_ru": "Базальноклеточная карцинома (гистология)",
    },
    {
        "isic_id": "ISIC_4558229",
        "filename": "isic_test_05_squamous_cell_carcinoma.jpg",
        "label_ru": "Плоскоклеточная карцинома in situ (гистология)",
    },
    {
        "isic_id": "ISIC_6372328",
        "filename": "isic_test_06_dermatofibroma.jpg",
        "label_ru": "Дерматофиброма",
    },
]


def _normalize_site(site: str | None) -> str | None:
    if not site:
        return None
    mapping = {
        "Lower extremity": "lower extremity",
        "Upper extremity": "upper extremity",
        "Trunk": "posterior torso",
        "Head and neck": "head/neck",
        "Palms/Soles": "palms/soles",
    }
    return mapping.get(site, site.lower())


def fetch_samples() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    test_cases: list[dict[str, Any]] = []

    for item in CURATED_CASES:
        isic_id = item["isic_id"]
        filename = item["filename"]

        resp = requests.get(f"{API_BASE}/{isic_id}/", timeout=20)
        resp.raise_for_status()
        record = resp.json()

        img_url = record["files"]["full"]["url"]
        img_resp = requests.get(img_url, timeout=20)
        img_resp.raise_for_status()

        out_path = SAMPLES_DIR / filename
        out_path.write_bytes(img_resp.content)

        clinical = record.get("metadata", {}).get("clinical", {})
        acquisition = record.get("metadata", {}).get("acquisition", {})

        diag_1 = str(clinical.get("diagnosis_1", "")).lower()
        ground_truth = "malignant" if diag_1 == "malignant" else "benign"
        diag_3 = clinical.get("diagnosis_3") or clinical.get("diagnosis_2") or clinical.get("diagnosis_1")
        diam_raw = clinical.get("clin_size_long_diam_mm")
        diam_mm = float(diam_raw) if diam_raw is not None else None

        metadata: dict[str, Any] = {
            "age_approx": clinical.get("age_approx"),
            "sex": clinical.get("sex"),
            "anatom_site_general": _normalize_site(clinical.get("anatom_site_1")),
            "clin_size_long_diam_mm": diam_mm,
            "tbp_tile_type": clinical.get("tbp_tile_type"),
        }
        metadata = {k: v for k, v in metadata.items() if v is not None}

        test_cases.append(
            {
                "id": isic_id,
                "filename": filename,
                "source": "ISIC 2024 Challenge (ISIC Archive Collection 390)",
                "attribution": record.get("attribution"),
                "copyright_license": record.get("copyright_license"),
                "ground_truth": ground_truth,
                "diagnosis": f"{diag_3} ({item['label_ru']})",
                "diagnosis_confirm_type": clinical.get("diagnosis_confirm_type"),
                "resolution": f"{acquisition.get('pixels_x')}x{acquisition.get('pixels_y')}",
                "metadata": metadata,
            }
        )
        print(
            f"Saved {filename} <- {isic_id} "
            f"({acquisition.get('pixels_x')}x{acquisition.get('pixels_y')}, "
            f"{len(img_resp.content)} bytes, {ground_truth}: {diag_3})"
        )

    cases_path = SAMPLES_DIR / "test_cases.json"
    cases_path.write_text(json.dumps(test_cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {cases_path} with {len(test_cases)} real ISIC 2024 test cases.")


if __name__ == "__main__":
    fetch_samples()
