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

#### 📊 Чекпойнт 2. Разведочный анализ данных (EDA) *(Ориентировочный дедлайн: 27 октября 23:59)*
- [ ] Загрузка и первичный анализ снимков и метаданных из семейства ISIC 2018.
- [ ] Исследование дисбаланса классов, особенностей изображений (артефакты, размеры, освещение).
- [ ] Проведение визуализации и формулирование выводов по результатам анализа.

#### 🧠 Чекпойнт 3. Первые ML-модели *(Ориентировочный дедлайн: 27 ноября 23:59)*
- [ ] Выбор целевых метрик качества классификации (например, Accuracy, F1-score, AUC-ROC).
- [ ] Обучение базовых ML-моделей (Baseline) на извлеченных признаках.
- [ ] Подбор гиперпараметров, проведение экспериментов и оценка первых результатов.

#### 🌐 Чекпойнт 4. ML-сервис *(Дедлайн: 15 декабря 23:59)*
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

Веб-сервис классификации патологий кожи (ISIC) реализован согласно эталонной слоистой архитектуре:

```
├── app/
│   ├── routes/     # Эндпоинты FastAPI (GET /info, /health, /stats, POST /forward, DELETE /history, /auth)
│   ├── schemas/    # Строго типизированные схемы Pydantic v2
│   ├── service.py  # ML-инференс, расчет confidence, квантили p50, p95, p99
│   ├── auth/       # Безопасность: PyJWT (HS256) + Argon2id, Depends(get_current_user), Depends(require_role)
│   ├── db/         # SQLAlchemy 2.0 ORM, Depends(get_db), MetaData naming_convention (users, prediction_logs)
│   ├── config.py   # Конфигурация pydantic-settings
│   └── main.py     # FastAPI приложение и lifespan
├── alembic/        # Воспроизводимые миграции схемы БД
├── Dockerfile      # Контейнер сервиса от непривилегированного пользователя USER appuser (порт 8000)
├── compose.yaml    # Запуск одной командой (db -> migrate -> api в сети backend)
└── .env.example    # Шаблон переменных окружения
```

### 1. Быстрый запуск сервиса (Docker Compose)

Запуск базы данных PostgreSQL 16, контейнера миграций Alembic и контейнера API одной командой:

```bash
docker compose up --build
```

Сервис доступен по адресу: `http://localhost:8000`.

### 2. Документация API (Swagger UI)

Интерактивная документация доступна в браузере:
* **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
* **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

### 3. Примеры запросов через curl

#### Проверка информации о сервисе (GET /info)
```bash
curl -X GET http://localhost:8000/info
```

#### Проверка готовности сервиса (GET /health)
```bash
curl -X GET http://localhost:8000/health
```

#### Авторизация и получение токета JWT (POST /auth/token)
В сервис предустановлен пользователь-администратор по умолчанию (`admin` / `admin12345`):
```bash
curl -X POST http://localhost:8000/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "admin12345"}'
```
Ответ:
```json
{"access_token": "<YOUR_TOKEN>", "token_type": "bearer"}
```

#### Инференс модели по изображению (POST /forward)
Передача снимка родинки (JPEG/PNG) через `multipart/form-data`:
```bash
curl -X POST http://localhost:8000/forward \
  -F "file=@tests/sample_lesion.jpg"
```
Ответ:
```json
{
  "id": 1,
  "input_filename": "sample_lesion.jpg",
  "predicted_class": "benign",
  "confidence": 0.8842,
  "latency_ms": 14.52,
  "status": "success",
  "created_at": "2026-12-23T20:00:00Z"
}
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

### 4. Локальный запуск и тесты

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
