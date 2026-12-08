"""Centralized configuration for data ingestion, training, and serving."""

from pathlib import Path

# Project root directory
ROOT_DIR: Path = Path(__file__).resolve().parent.parent

# OpenML dataset configuration
OPENML_DATASET_ID: int = 43939
TARGET_COLUMN: str = "median_house_value"

# Train/test split parameters
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

# Artifact storage paths
MODELS_DIR: Path = ROOT_DIR / "models"
MODEL_PATH: Path = MODELS_DIR / "price_model.joblib"