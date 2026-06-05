from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


BASE_DIR = Path(__file__).resolve().parent

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")


def get_path(env_name: str, default: str) -> Path:
    value = os.getenv(env_name, default)
    path = Path(value)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path


def get_float(env_name: str, default: str) -> float:
    value = os.getenv(env_name, default)
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a number, got: {value!r}") from exc


MODEL_PATH = get_path("BRAIN_TUMOR_MODEL_PATH", "saved_models3_predict/best_model2.pt")
DATA_YAML_PATH = get_path("BRAIN_TUMOR_DATA_YAML", "brain_tumor.yaml")
DATASET_ROOT = get_path("BRAIN_TUMOR_DATASET_ROOT", "datasets/dataset2")
OUTPUT_DIR = get_path("BRAIN_TUMOR_OUTPUT_DIR", "test_results")
PLOTS_DIR = get_path("BRAIN_TUMOR_PLOTS_DIR", "plots")
REPORTS_DIR = get_path("BRAIN_TUMOR_REPORTS_DIR", "reports")
CASE_DB_PATH = get_path("BRAIN_TUMOR_CASE_DB", "data/cases.db")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "deepseek-chat")

DEFAULT_CONF = get_float("BRAIN_TUMOR_CONF", "0.25")
DEFAULT_IOU = get_float("BRAIN_TUMOR_IOU", "0.5")
DEFAULT_DEVICE = os.getenv("BRAIN_TUMOR_DEVICE", "cpu")
DEFAULT_TASK = os.getenv("BRAIN_TUMOR_TASK", "segment")

DISCLAIMER = (
    "Medical disclaimer: this system is for imaging assistance, research demos, "
    "and teaching only. It cannot replace professional physicians, clinical "
    "diagnosis, treatment advice, pathology, or medical decision making."
)
