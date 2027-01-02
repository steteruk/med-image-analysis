"""Скрипт демонстрации и тестирования всех эндпоинтов API с подготовленными примерами данных."""

import json
import os
from pathlib import Path
import httpx

BASE_URL = "http://localhost:8000"
SAMPLES_DIR = Path("samples")


def print_step(title: str) -> None:
    print(f"\n{'='*70}\n[STEP] {title}\n{'='*70}")


def run_api_demo() -> None:
    client = httpx.Client(base_url=BASE_URL, timeout=30.0)

    # 1. GET /info
    print_step("1. Проверка GET /info (Описание сервиса и архитектуры)")
    resp = client.get("/info")
    print(f"Status: {resp.status_code}")
    print(json.dumps(resp.json(), indent=2, ensure_ascii=False))

    # 2. GET /health
    print_step("2. Проверка GET /health (Readiness check)")
    resp = client.get("/health")
    print(f"Status: {resp.status_code}")
    print(json.dumps(resp.json(), indent=2, ensure_ascii=False))

    # 3. POST /auth/token (Получение токена администратора)
    print_step("3. POST /auth/token (Авторизация по паролю Argon2id -> JWT Bearer)")
    admin_username = os.getenv("DEFAULT_ADMIN_USERNAME", "admin")
    admin_password = os.getenv("DEFAULT_ADMIN_PASSWORD")
    if not admin_password:
        raise RuntimeError("Set DEFAULT_ADMIN_PASSWORD environment variable before running this script.")
    login_data = {"username": admin_username, "password": admin_password}
    resp = client.post("/auth/token", json=login_data)
    print(f"Status: {resp.status_code}")
    token = resp.json()["access_token"]
    print(f"Получен JWT Токен (первые 40 символов): {token[:40]}...")
    auth_headers = {"Authorization": f"Bearer {token}"}

    # 4. POST /forward с одиночным снимком невуса и метаданными ISIC 2024
    print_step("4. POST /forward (Одиночный снимок: Невус + метаданные ISIC 2024)")
    img1_path = SAMPLES_DIR / "isic_test_01_benign_nevus.jpg"
    files = {"file": (img1_path.name, open(img1_path, "rb"), "image/jpeg")}
    meta_benign = {
        "age_approx": "35",
        "sex": "female",
        "anatom_site_general": "lower extremity",
        "clin_size_long_diam_mm": "4.2",
    }
    resp = client.post("/forward", files=files, data=meta_benign, headers=auth_headers)
    print(f"Status: {resp.status_code}")
    data = resp.json()
    print(f"Диагноз (ISIC 2024): {data['predicted_class']} (Уверенность: {round(data['confidence']*100, 1)}%)")
    print(f"Контур (ISIC 2018): Обнаружен = {data['lesion_detected']}, Площадь = {data['lesion_area_percentage']}%")
    print(f"Задержка: {data['latency_ms']} ms")
    print(f"Длина Base64 контура: {len(data['annotated_image_base64'])} символов")

    # 5. POST /forward с меланомой (высокий риск: 65 лет, спина, 9.5 мм)
    print_step("5. POST /forward (Одиночный снимок: Меланома + клинические метаданные)")
    img2_path = SAMPLES_DIR / "isic_test_02_melanoma.jpg"
    files = {"file": (img2_path.name, open(img2_path, "rb"), "image/jpeg")}
    meta_melanoma = {
        "age_approx": "65",
        "sex": "male",
        "anatom_site_general": "posterior torso",
        "clin_size_long_diam_mm": "9.5",
    }
    resp = client.post("/forward", files=files, data=meta_melanoma, headers=auth_headers)
    print(f"Status: {resp.status_code}")
    data = resp.json()
    print(f"Диагноз (ISIC 2024): {data['predicted_class']} (Уверенность: {round(data['confidence']*100, 1)}%)")
    print(f"Контур (ISIC 2018): Обнаружен = {data['lesion_detected']}, Площадь = {data['lesion_area_percentage']}%")

    # 6. POST /forward с пакетной загрузкой нескольких снимков одновременно
    print_step("6. POST /forward (Пакетная загрузка: 2 снимка одновременно)")
    multi_files = [
        ("files", (img1_path.name, open(img1_path, "rb"), "image/jpeg")),
        ("files", (img2_path.name, open(img2_path, "rb"), "image/jpeg")),
    ]
    resp = client.post("/forward", files=multi_files, headers=auth_headers)
    print(f"Status: {resp.status_code}")
    batch_results = resp.json()
    print(f"Обработано снимков в пакете: {len(batch_results)}")
    for i, res in enumerate(batch_results, 1):
        print(f"  [{i}] Файл: {res['input_filename']} -> {res['predicted_class']} ({round(res['confidence']*100, 1)}%), Контур: {res['lesion_area_percentage']}%")

    # 7. GET /history
    print_step("7. GET /history (История предсказаний в БД)")
    resp = client.get("/history?limit=5")
    print(f"Status: {resp.status_code}")
    hist = resp.json()
    print(f"Всего записей в БД: {hist['total']}")
    for item in hist["items"]:
        print(f"  #ID {item['id']}: {item['input_filename']} | {item['predicted_class']} | {round(item['confidence']*100, 1)}% | {item['latency_ms']} ms")

    # 8. GET /stats
    print_step("8. GET /stats (Квантили задержки p50, p95, p99 и метрики сервиса)")
    resp = client.get("/stats")
    print(f"Status: {resp.status_code}")
    print(json.dumps(resp.json(), indent=2, ensure_ascii=False))

    # 9. DELETE /history
    print_step("9. DELETE /history (Очистка истории под JWT токеном admin)")
    resp = client.delete("/history", headers=auth_headers)
    print(f"Status: {resp.status_code}")
    print(json.dumps(resp.json(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_api_demo()
