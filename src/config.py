"""
Project Configuration and Canonical Constants
Defines directory paths, random seeds, schema definitions, operational thresholds,
and hyperparameter defaults for the Food Delivery Risk Intelligence system.
"""

from pathlib import Path
from typing import List, Dict, Any

# Base Directory Resolution
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
DOCS_DIR = BASE_DIR / "docs"

# Data Files (~98.4k cleaned synthetic dataset; original 5,500-row prototype preserved separately)
DEFAULT_SYNTHETIC_ROWS: int = 98417
RAW_DATA_PATH = DATA_DIR / "food_delivery_orders_raw.csv"
CLEANED_DATA_PATH = DATA_DIR / "food_delivery_orders_cleaned.csv"

# Output Deliverables
MODEL_METRICS_PATH = OUTPUTS_DIR / "model_metrics.txt"
ANALYSIS_REPORT_PATH = OUTPUTS_DIR / "analysis_report.txt"
FEATURE_IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance.csv"
MODEL_OUTPUTS_JSON_PATH = OUTPUTS_DIR / "model_outputs.json"
SAMPLE_DATA_JSON_PATH = OUTPUTS_DIR / "sample_data.json"

# Random Seeds & Splits
RANDOM_SEED: int = 42
TEST_SPLIT_SIZE: float = 0.20
CALIBRATION_SPLIT_SIZE: float = 0.20  # For Conformal Prediction within training set

# Expected Dataset Schema
REQUIRED_COLUMNS: List[str] = [
    "order_id",
    "distance_km",
    "preparation_time_min",
    "traffic",
    "weather",
    "hour",
    "number_of_items",
    "order_value",
    "restaurant_rating",
    "courier_rating",
    "estimated_delivery_min",
    "actual_delivery_min",
    "customer_rating",
    "satisfaction",
]

# Pre-dispatch Features (Zero Target Leakage)
NUMERICAL_FEATURES: List[str] = [
    "distance_km",
    "preparation_time_min",
    "hour",
    "number_of_items",
    "order_value",
    "estimated_delivery_min",
    "restaurant_rating",
    "courier_rating",
]

CATEGORICAL_FEATURES: List[str] = [
    "traffic",
    "weather",
]

ALL_FEATURE_COLS: List[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Target Variables
REGRESSION_TARGET: str = "actual_delivery_min"
CLASSIFICATION_TARGET: str = "satisfaction"
RAW_RATING_TARGET: str = "customer_rating"

# Operational Thresholds (Configurable)
SLA_DELIVERY_THRESHOLD_MIN: float = 40.0   # Operational target: delivery under 40 mins
SATISFACTION_RATING_THRESHOLD: float = 4.0 # 4.0 - 5.0 = Satisfied, <4.0 = Not Satisfied
CONFORMAL_CONFIDENCE_LEVEL: float = 0.90   # 90% two-sided prediction interval (alpha = 0.10)

# Multi-Factor Priority Risk Score Weights (Sum = 1.0)
DEFAULT_RISK_WEIGHTS: Dict[str, float] = {
    "w_delay": 0.35,        # Weight for probability of exceeding delivery SLA
    "w_dissat": 0.35,       # Weight for probability of customer dissatisfaction
    "w_severity": 0.15,     # Weight for projected delay magnitude beyond SLA
    "w_uncertainty": 0.15,  # Weight for prediction interval width (uncertainty penalty)
}

# Risk Category Thresholds (Score in [0, 100])
RISK_LEVEL_THRESHOLDS: Dict[str, float] = {
    "LOW": 30.0,
    "MODERATE": 50.0,
    "HIGH": 70.0,
    # Above 70 is CRITICAL
}


def ensure_directories() -> None:
    """Ensure all required workspace folders exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
