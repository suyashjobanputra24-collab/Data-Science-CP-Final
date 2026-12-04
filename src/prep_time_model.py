"""
Preparation Time Prediction Module for FoodOps AI
Trains and evaluates a dedicated regressor to predict restaurant kitchen preparation time
strictly from pre-kitchen / order-intake features (excluding post-kitchen & delivery targets).
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED, TEST_SPLIT_SIZE

# Strictly supported pre-kitchen features present in the canonical dataset
PREP_NUMERICAL_FEATURES: List[str] = [
    "number_of_items",
    "order_value",
    "hour",
    "restaurant_rating",
    "distance_km",
]
PREP_CATEGORICAL_FEATURES: List[str] = ["traffic", "weather"]
PREP_TARGET: str = "preparation_time_min"


def train_prep_time_models(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Benchmark and select the best model for predicting kitchen preparation time.
    Excludes estimated_delivery_min and actual_delivery_min to guarantee zero target leakage.
    """
    clean_df = df.dropna(subset=[PREP_TARGET]).copy()
    X = clean_df[PREP_NUMERICAL_FEATURES + PREP_CATEGORICAL_FEATURES]
    y = clean_df[PREP_TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT_SIZE, random_state=RANDOM_SEED
    )

    candidates = {
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=100, max_depth=5, random_state=RANDOM_SEED),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=RANDOM_SEED, n_jobs=-1),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_SEED),
    }

    benchmarks = []
    fitted = {}
    for name, est in candidates.items():
        prep = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), PREP_NUMERICAL_FEATURES),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(drop="first", handle_unknown="ignore"))]), PREP_CATEGORICAL_FEATURES),
        ])
        pipe = Pipeline([("preprocessor", prep), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        fitted[name] = pipe
        benchmarks.append({
            "Model": name,
            "MAE (min)": round(float(mean_absolute_error(y_test, preds)), 2),
            "RMSE (min)": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
            "R² Score": round(float(r2_score(y_test, preds)), 4),
        })

    benchmarks.sort(key=lambda r: r["RMSE (min)"])
    best_name = benchmarks[0]["Model"]

    return {
        "best_model_name": best_name,
        "best_pipeline": fitted[best_name],
        "benchmarks": benchmarks,
        "features_used": PREP_NUMERICAL_FEATURES + PREP_CATEGORICAL_FEATURES,
        "test_samples": len(X_test),
        "mean_prep_min": round(float(y.mean()), 2),
        "std_prep_min": round(float(y.std()), 2),
        "note": (
            "Model predicts kitchen prep time solely from order-intake attributes; "
            "high variance reflects unmeasured kitchen staffing/queue state in the canonical dataset."
        ),
    }
