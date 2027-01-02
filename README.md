# 🔬 med-image-analysis

> **Тема проекта:** Исследование алгоритмов машинного и глубинного обучения для обработки и анализа медицинских изображений (семейство датасетов ISIC 2018 и ISIC 2024), а также разработка веб-сервиса для автоматизированной классификации кожных патологий.

---

## 👥 Команда проекта

| Роль | ФИО |
| :--- | :--- |
| **Куратор** | Белый Роман |
| **Разработчик** | Тетерук Сергей Валерьевич |
| **Разработчик** | Тетерук Дмитрий Валерьевич |

---

## 📊 О проекте

Система анализа медицинских изображений и классификации кожных патологий на базе алгоритмов ML/DL с использованием семейства датасетов ISIC 2018. Проект включает в себя исследование современных архитектур компьютерного зрения (Computer Vision) и создание готового к развертыванию веб-сервиса для автоматического прогнозирования по снимкам.

* **Датасеты:** семейство задач [ISIC 2018 (Tasks 1, 2, 3)](https://paperswithcode.com) и [ISIC 2024](https://www.kaggle.com/competitions/isic-2024-challenge) (бинарная классификация по снимку и метаданным; учебное исследование)

---

## 🗂️ Структура репозитория

В репозитории два независимых исследования. Общий код вынесен в `common/`, всё остальное разложено по папкам исследований.

```
src/yp_med_image_analysis/
├── common/      # метрики, групповые сплиты, утилиты CNN, пути — без привязки к датасету
├── isic2024/    # ISIC 2024: data, cv (сплиты), cnn (обучение), tabular, fusion, evaluate, select
└── isic2018/    # ISIC 2018 (Tasks 1–3), пока пусто
scripts/isic2024/          # тонкие команды запуска: uv run python scripts/isic2024/train_cnn.py ...
scripts/isic2024/legacy/   # устаревшие скрипты первого эксперимента (в текущем процессе не нужны)
notebooks/isic2024/        # EDA и итоговый отчёт ML.ipynb (собирается scripts/isic2024/build_ml_notebook.py)
notebooks/isic2018/        # EDA ISIC 2018
tests/{common,isic2024}/   # uv run pytest
data/raw/task_2024/        # сырые данные (в git не попадают)
data/processed/isic2024/splits_<эксперимент>.csv   # сплиты (кто в тесте, кто в каком фолде)
reports/isic2024/<эксперимент>/   # метрики, OOF, selection.json; маленькие результаты коммитятся
models/isic2024/<эксперимент>/<модель>/fold<k>.pt   # веса (в git не попадают)
logs/isic2024/<эксперимент>/      # логи (в git не попадают)
```

**Эксперимент = имя** (`exp2_seed7`, `exp3_seed11`, ...): переменная окружения `ISIC_EXPERIMENT` (по умолчанию `exp2_seed7`) выбирает
сплит, папки отчётов, весов и логов. Новый сплит: `ISIC_EXPERIMENT=exp4_seed21 uv run python scripts/isic2024/make_splits.py --seed 21`.

**Эксперимент ISIC 2024 по шагам** (подробнее — в докстрингах скриптов):
`make_splits.py` → `run_baselines.sh` → `run_improve.sh` + `tabular_search.py` → `finalize.py --stage select` → `run_final.sh` → `build_ml_notebook.py` и выполнение `ML.ipynb`.

---

## 📅 План работы по чекпойнтам (2026/2027 уч. год)
*(Будет изменяться в процессе разработки)*

#### ✅ Чекпойнт 1. Старт и планирование *(Дедлайн: 6 октября 23:59)*
- [x] Создать чат с командой и добавить куратора Белого Романа.
- [x] Созвониться с куратором и познакомиться.
- [x] Зафиксировать итоговую тему работы и годовой план.
- [x] Создать красивый README.md на GitHub и отправить ссылку на peer-reviewer.

#### ✅ Чекпойнт 2. Разведочный анализ данных (EDA) *(Ориентировочный дедлайн: 27 октября 23:59)*
- [x] Загрузка и первичный анализ снимков и метаданных из семейства ISIC 2018.
- [x] Исследование дисбаланса классов, особенностей изображений (артефакты, размеры, освещение).
- [x] Проведение визуализации и формулирование выводов по результатам анализа.

#### ✅ Чекпойнт 3. Первые ML-модели *(Ориентировочный дедлайн: 27 ноября 23:59)*
- [x] Выбор целевых метрик качества классификации (например, Accuracy, F1-score, AUC-ROC).
- [x] Обучение базовых ML-моделей (Baseline) на извлеченных признаках.
- [x] Подбор гиперпараметров, проведение экспериментов и оценка первых результатов.

#### ✅ Чекпойнт 4. ML-сервис *(Дедлайн: 15 декабря 23:59)*
- [x] Реализация полноценного веб-сервиса на базе **FastAPI** (в рамках дисциплины «Инструменты разработки» PRO).
- [x] Создание эндпоинта `POST /forward` для приема изображений (multipart/form-data), выполнения инференса обученной модели и выдачи прогноза с расчётом confidence.
- [x] Слоистая архитектура: routes + schemas, service, auth + security, db + models.
- [x] База данных: PostgreSQL 16 + volume, SQLAlchemy 2.0 ORM с MetaData naming_convention, таблицы `users` и `prediction_logs`.
- [x] Воспроизводимые миграции схемы через Alembic (`alembic upgrade head`).
- [x] Авторизация и безопасность: выдача и проверка PyJWT (HS256) и хеширование паролей Argon2id (`Depends(get_current_user)`, `Depends(require_role)`).
- [x] Статистика и мониторинг: `GET /stats` с квантилями времени ответа (p50, p95, p99) и защищённый `DELETE /history`.
- [x] Dockerfile (непривилегированный `USER appuser`) + `compose.yaml` (сеть `backend`, запуск одной командой: `db` -> `migrate` -> `api`).
- [x] Конфигурация через `pydantic-settings` и шаблон `.env.example`.
- [x] Инженерная оснастка: `pyproject.toml`, чистый проход `ruff` и `mypy`, тесты на `pytest` и `TestClient`.

#### 🛡️ Промежуточная защита проекта *(Ориентировочные даты: 10–15 января)*
- [ ] Подготовка презентации о проделанной за 1-й семестр работе.
- [ ] Выступление с докладом перед комиссией и защита планов на 2-й семестр.

#### 📈 Чекпойнт 5. Улучшение ML-модели *(Ориентировочный дедлайн: 15 марта 23:59)*
- [ ] Усложнение текущих решений: продвинутая работа с признаками (feature engineering).
- [ ] Аугментация, очистка и балансировка данных для повышения устойчивости алгоритмов.
- [ ] Анализ изменений в метриках качества.

#### 🕸️ Чекпойнт 6. Нейронные сети *(Ориентировочный дедлайн: 5 мая 23:59)*
- [ ] Применение глубокого обучения (Deep Learning) и специализированных CV-архитектур (CNN, ViT).
- [ ] Сравнение нейросетевых подходов с классическими ML-моделями, формулирование выводов.

#### 🛠️ Чекпойнт 7. Финальные доработки *(В течение мая–июня)*
- [ ] Настройка **MLflow** для строгого логирования и обеспечения воспроизводимости экспериментов.
- [ ] Переобучение и сохранение артефактов лучшей финальной модели.
- [ ] Глубокий анализ ошибок (error analysis) и тестирование модели на устойчивость.

---

## 🚀 Сервис на FastAPI (Чекпойнт 4)

Веб-сервис комплексного анализа патологий кожи объединяет два исследования (ISIC 2024 и ISIC 2018) с инференсом реально обученных бейзлайн-моделей команды из `src/yp_med_image_analysis/` через **ONNX Runtime** и интерактивным веб-интерфейсом:

* **ISIC 2024 (Классификация):** обученная модель `swin_t_224_lr05` (fold 0, эксперимент `exp2_seed7`, CV mean pAUC 0.1511; веса `models/isic2024/baseline/image_swin_t_224_lr05_fold0_fp16.pt`) предсказывает вероятность злокачественности (`benign` / `malignant`) и confidence напрямую по снимку (без ручных эвристик).
* **ISIC 2018 (Сегментация):** обученная модель `unet_256_ep40` (эксперимент `exp1_seed42`, test Dice 0.8756, IoU 0.802; веса `models/isic2018/baseline/segmenter_unet_256_ep40_fp16.pt`) строит бинарную маску поражения и обводит контур образования на исходном снимке.
* **Воспроизводимый экспорт в ONNX:** `uv run python scripts/export_onnx.py` (также выполняется автоматически при сборке `Dockerfile`) загружает реальные `.pt`-веса в архитектуры из `src/yp_med_image_analysis/`, экспортирует их в `models/onnx/` и проверяет численное совпадение выходов PyTorch и ONNX Runtime.
* **Веб-интерфейс:** современный интерфейс с интерактивной загрузкой, предпросмотром, выделением контура, метриками и мониторингом доступен прямо по адресу `http://localhost:8000/`.

```
├── app/
│   ├── routes/       # Эндпоинты FastAPI (GET /info, /health, /stats, POST /forward, DELETE /history, /auth)
│   ├── schemas/      # Строго типизированные схемы Pydantic v2
│   ├── service.py    # Гибридный сервис инференса, квантили p50, p95, p99
│   ├── onnx_engine.py# Движок ONNX Runtime (ISIC 2024 классификация + ISIC 2018 контуринг)
│   ├── static/       # Интерактивный веб-интерфейс (HTML5, Tailwind, JS)
│   ├── auth/         # Безопасность: PyJWT (HS256) + Argon2id, Depends(get_current_user), Depends(require_role)
│   ├── db/           # SQLAlchemy 2.0 ORM, Depends(get_db), MetaData naming_convention (users, prediction_logs)
│   ├── config.py     # Конфигурация pydantic-settings
│   └── main.py       # FastAPI приложение, lifespan, статика
├── models/onnx/      # Экспортированные графы ONNX для быстрого инференса
├── alembic/          # Воспроизводимые миграции схемы БД
├── Dockerfile        # Контейнер сервиса от непривилегированного пользователя USER appuser (порт 8000)
├── compose.yaml      # Запуск одной командой (db -> migrate -> api в сети backend)
└── .env.example      # Шаблон переменных окружения
```

### 1. Быстрый запуск сервиса (Docker Compose)

Секреты и конфигурация безопасно передаются через файл окружения `.env`. Для быстрого старта создайте `.env` из шаблона `.env.example` и запустите сервис одной командой:

```bash
cp -n .env.example .env && docker compose up --build
```

Команда автоматически создаст локальный `.env`, запустит базу данных PostgreSQL 16, применит миграции Alembic и поднимет сервис FastAPI в изолированной docker-сети `backend`.

* **Интерактивный веб-интерфейс:** [http://localhost:8000/](http://localhost:8000/)
* **Документация Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
* **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

### 2. Примеры запросов через curl

#### Проверка информации о сервисе и ONNX пайплайне (GET /info)
```bash
curl -X GET http://localhost:8000/info
```

#### Проверка готовности сервиса (GET /health)
```bash
curl -X GET http://localhost:8000/health
```

#### Авторизация и получение токена JWT (POST /auth/token)
Учётные данные администратора по умолчанию задаются через обязательные переменные окружения `DEFAULT_ADMIN_USERNAME` и `DEFAULT_ADMIN_PASSWORD` в `.env`:
```bash
curl -X POST http://localhost:8000/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "<DEFAULT_ADMIN_PASSWORD>"}'
```
Ответ:
```json
{"access_token": "<YOUR_TOKEN>", "token_type": "bearer"}
```

#### Комплексный инференс с метаданными ISIC 2024 (POST /forward)
Передача снимка родинки с клиническими метаданными пациента (возраст, пол, локализация, диаметр образования):
```bash
curl -X POST http://localhost:8000/forward \
  -F "file=@samples/isic_test_02_melanoma.jpg" \
  -F "age_approx=65" \
  -F "sex=male" \
  -F "anatom_site_general=posterior torso" \
  -F "clin_size_long_diam_mm=9.5"
```
Ответ:
```json
{
  "id": 1,
  "input_filename": "isic_test_02_melanoma.jpg",
  "predicted_class": "malignant",
  "confidence": 0.742,
  "latency_ms": 154.3,
  "status": "success",
  "lesion_detected": true,
  "lesion_area_percentage": 24.15,
  "annotated_image_base64": "data:image/jpeg;base64,...",
  "metadata": {
    "age_approx": 65,
    "sex": "male",
    "anatom_site_general": "posterior torso",
    "clin_size_long_diam_mm": 9.5
  },
  "created_at": "2026-12-26T20:59:00Z"
}
```

#### Пакетная загрузка нескольких снимков одновременно (Batch POST /forward)
Сервис поддерживает одновременную передачу пакета снимков:
```bash
curl -X POST http://localhost:8000/forward \
  -F "files=@samples/isic_test_01_benign_nevus.jpg" \
  -F "files=@samples/isic_test_02_melanoma.jpg"
```
Ответ — массив предсказаний `[ { ... }, { ... } ]` с контурами для каждого снимка.

#### Запуск готового тестового сценария всех API
В репозиторий включен готовый скрипт с тестовыми снимками и метаданными:
```bash
uv run python scripts/test_api_requests.py
```

#### Просмотр истории предсказаний (GET /history)
```bash
curl -X GET "http://localhost:8000/history?limit=10&offset=0"
```

#### Статистика вызовов и квантили задержки p50, p95, p99 (GET /stats)
```bash
curl -X GET http://localhost:8000/stats
```
Ответ:
```json
{
  "total_requests": 42,
  "successful_predictions": 42,
  "failed_requests": 0,
  "error_rate": 0.0,
  "latency_quantiles": {
    "p50_ms": 14.2,
    "p95_ms": 28.6,
    "p99_ms": 35.1
  }
}
```

#### Очистка истории (DELETE /history) — защищено JWT (Admin only)
```bash
curl -X DELETE http://localhost:8000/history \
  -H "Authorization: Bearer <YOUR_ACCESS_TOKEN>"
```

### 3. Локальный запуск и тесты

```bash
# Запуск тестов TestClient и pytest
uv run pytest tests/test_api.py -v

# Проверка линтером ruff
uv run ruff check .

# Проверка типов mypy
uv run mypy app/ tests/test_api.py
```

---

## 🛠️ Стек технологий
*(Будет дополняться в процессе разработки)*
* **Languages:** Python
* **ML/DL:** PyTorch / TensorFlow, OpenCV, Scikit-Learn, MLflow
* **Web:** FastAPI

---
*Проект выполняется в рамках 1 курса магистерской программы «Искусственный интеллект» 2026/2027 учебного года.*
