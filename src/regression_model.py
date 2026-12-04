"""
Delivery Time Prediction — Multiple Linear Regression Module
Builds an end-to-end scikit-learn pipeline for predicting delivery duration.
Ensures zero data leakage by fitting preprocessing strictly on training data.
Evaluates on held-out test data using MAE, RMSE, and R².
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import MODEL_METRICS_PATH, ensure_directories_exist


def build_regression_pipeline() -> Tuple[Pipeline, list, list]:
    """
    Construct a scikit-learn Pipeline incorporating numerical scaling/imputation
    and categorical one-hot encoding into a LinearRegression estimator.
    """
    numerical_features = [
        "distance_km",
        "preparation_time_min",
        "hour",
        "number_of_items",
        "order_value",
        "estimated_delivery_min",
        "restaurant_rating",
        "courier_rating",
    ]

    categorical_features = [
        "traffic",
        "weather",
    ]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    full_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])

    return full_pipeline, numerical_features, categorical_features


def train_and_evaluate_regression(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train and evaluate the multiple linear regression model on a held-out test set.

    Args:
        df: Cleaned dataset.
        test_size: Proportion of test records (default 20%).
        random_state: Fixed random seed for reproducible splitting.
        verbose: If True, print detailed evaluation output to terminal.

    Returns:
        Dictionary of model performance metrics and predictions.
    """
    ensure_directories_exist()
    pipeline, num_cols, cat_cols = build_regression_pipeline()
    feature_cols = num_cols + cat_cols
    target_col = "actual_delivery_min"

    # Filter out any records missing the target variable
    data = df.dropna(subset=[target_col]).copy()

    X = data[feature_cols]
    y = data[target_col]

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Fit pipeline strictly on the training set (zero data leakage)
    pipeline.fit(X_train, y_train)

    # Predict on held-out test set
    y_pred = pipeline.predict(X_test)

    # Compute evaluation metrics on held-out test set
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Inspect regression coefficients
    regressor = pipeline.named_steps["regressor"]
    preprocessor = pipeline.named_steps["preprocessor"]
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(cat_cols))
    all_feature_names = num_cols + cat_feature_names
    coefficients = pd.DataFrame({
        "Feature": all_feature_names,
        "Coefficient": np.round(regressor.coef_, 4),
    }).sort_values(by="Coefficient", key=abs, ascending=False)

    # Sample predictions table for terminal display
    sample_df = pd.DataFrame({
        "Order_ID": data.loc[y_test.index[:8], "order_id"].values if "order_id" in data.columns else [f"Record_{i}" for i in range(8)],
        "Distance (km)": X_test.iloc[:8]["distance_km"].values,
        "Prep Time (min)": X_test.iloc[:8]["preparation_time_min"].values,
        "Traffic": X_test.iloc[:8]["traffic"].values,
        "Actual (min)": np.round(y_test.iloc[:8].values, 1),
        "Predicted (min)": np.round(y_pred[:8], 1),
        "Absolute Error": np.round(np.abs(y_test.iloc[:8].values - y_pred[:8]), 1),
    })

    metrics_text = (
        "==========================================================\n"
        " MODEL EVALUATION METRICS: MULTIPLE LINEAR REGRESSION\n"
        " Target Variable: actual_delivery_min\n"
        " (Evaluated strictly on held-out 20% test set)\n"
        "==========================================================\n"
        f"Training Records:            {len(X_train):,}\n"
        f"Testing Records (Held-out):  {len(X_test):,}\n"
        f"Mean Absolute Error (MAE):   {mae:.2f} minutes\n"
        f"Root Mean Squared Error (RMSE): {rmse:.2f} minutes\n"
        f"R-squared Score (R²):        {r2:.4f} ({r2*100:.2f}% variance explained)\n"
        "==========================================================\n"
    )

    # Append to model_metrics.txt
    with open(MODEL_METRICS_PATH, "w", encoding="utf-8") as f:
        f.write(metrics_text + "\n")

    if verbose:
        print("\n" + "=" * 68)
        print("          MULTIPLE LINEAR REGRESSION: DELIVERY TIME PREDICTION")
        print("=" * 68)
        print(f"[*] Training Sample: {len(X_train):,} orders | Held-out Test Sample: {len(X_test):,} orders")
        print(f"[*] Data Leakage Safeguard: Preprocessing transformers fitted on X_train only.\n")

        print("--- Model Performance Metrics (On Held-Out Test Set) ---")
        print(f"  • Mean Absolute Error (MAE):       {mae:.2f} minutes")
        print(f"    (On average, delivery predictions deviate by ~{mae:.1f} min from reality)")
        print(f"  • Root Mean Squared Error (RMSE):  {rmse:.2f} minutes")
        print(f"    (Penalizes larger deviations more heavily; typical error variance)")
        print(f"  • Coefficient of Determination (R²): {r2:.4f}")
        print(f"    ({r2*100:.2f}% of the total variance in actual delivery time is explained)")

        print("\n--- Model Coefficients (Standardized / One-Hot Impact) ---")
        print(coefficients.head(10).to_string(index=False))

        print("\n--- Sample Test Predictions vs. Ground Truth ---")
        print(sample_df.to_string(index=False))

        print(f"\n[+] Regression metrics successfully saved to: {MODEL_METRICS_PATH.resolve()}")
        print("=" * 68 + "\n")

    return {
        "pipeline": pipeline,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "coefficients": coefficients,
        "sample_predictions": sample_df,
    }


if __name__ == "__main__":
    from src.data_loader import load_cleaned_data
    df = load_cleaned_data()
    train_and_evaluate_regression(df)
