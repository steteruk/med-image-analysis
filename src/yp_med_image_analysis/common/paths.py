"""Корневые пути репозитория. Каждое исследование держит свои артефакты в подпапке с именем исследования."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW_ROOT = ROOT / "data" / "raw"
PROCESSED_ROOT = ROOT / "data" / "processed"
REPORTS_ROOT = ROOT / "reports"
MODELS_ROOT = ROOT / "models"
LOGS_ROOT = ROOT / "logs"
