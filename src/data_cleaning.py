"""
Data Cleaning Module
Performs missing value assessment, deduplication, statistical imputation,
IQR-based outlier detection and robust capping, preserving unrated customer data.
"""

from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd


def detect_iqr_outliers(df: pd.DataFrame, column: str, multiplier: float = 1.5) -> Tuple[int, float, float, pd.Series]:
    """
    Detect outliers using the Interquartile Range (IQR) method.

    Formula:
        IQR = Q3 - Q1
        Lower Fence = Q1 - 1.5 * IQR
        Upper Fence = Q3 + 1.5 * IQR

    Args:
        df: DataFrame containing the column.
        column: Numerical column name.
        multiplier: IQR multiplier (default 1.5 for standard outliers).

    Returns:
        Tuple of (outlier_count, lower_fence, upper_fence, outlier_mask).
    """
    series = df[column].dropna()
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - (multiplier * iqr)
    upper_fence = q3 + (multiplier * iqr)

    mask = (df[column] < lower_fence) | (df[column] > upper_fence)
    return int(mask.sum()), float(lower_fence), float(upper_fence), mask


def clean_dataset(
    df_raw: pd.DataFrame,
    save_path: Optional[Path] = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute the comprehensive end-to-end data cleaning pipeline.

    Steps:
    1. Assess initial dimensions and schema.
    2. Identify and remove duplicate records.
    3. Audit and handle missing values:
       - Numerical features imputed using column median (fitted on cleanable subset).
       - Categorical features imputed using mode.
       - IMPORTANT: customer_rating and satisfaction missing values are deliberately
         PRESERVED as NaN to avoid fabricating customer sentiment data.
    4. Detect outliers across key operational metrics using IQR.
    5. Treat extreme operational outliers via winsorization/capping to avoid data loss.
    6. Save cleaned data to disk.
    7. Generate before/after summary.

    Args:
        df_raw: Raw DataFrame loaded from CSV.
        save_path: Optional destination Path for cleaned CSV.
        verbose: If True, print formatted progress and summaries to terminal.

    Returns:
        Tuple of (cleaned_dataframe, cleaning_metrics_dict).
    """
    df = df_raw.copy()
    initial_shape = df.shape
    metrics: Dict[str, Any] = {
        "initial_rows": initial_shape[0],
        "initial_cols": initial_shape[1],
    }

    if verbose:
        print("\n" + "=" * 65)
        print("                 DATA CLEANING PIPELINE")
        print("=" * 65)
        print(f"[*] Initial Dataset Dimensions: {initial_shape[0]:,} rows x {initial_shape[1]} columns")

    # Step 1: Duplicate Detection and Removal
    initial_duplicates = int(df.duplicated().sum())
    metrics["duplicates_found"] = initial_duplicates
    if initial_duplicates > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        if verbose:
            print(f"[+] Identified and removed {initial_duplicates} duplicate records.")
    else:
        if verbose:
            print("[+] No duplicate records detected.")
    metrics["post_dedup_rows"] = len(df)

    # Step 2: Missing Value Audit
    missing_before = df.isnull().sum()
    metrics["missing_before"] = missing_before.to_dict()

    if verbose:
        print("\n--- Missing Values Audit (Before Imputation) ---")
        missing_table = pd.DataFrame({
            "Column": missing_before.index,
            "Missing Count": missing_before.values,
            "Missing (%)": np.round((missing_before.values / len(df)) * 100, 2),
        })
        print(missing_table.to_string(index=False))

    # Step 3: Imputation
    # Numerical features: Impute with median
    numerical_impute_cols = [
        "distance_km",
        "preparation_time_min",
        "number_of_items",
        "order_value",
        "restaurant_rating",
        "courier_rating",
        "estimated_delivery_min",
        "actual_delivery_min",
    ]
    imputed_values = {}
    for col in numerical_impute_cols:
        if col in df.columns and df[col].isnull().sum() > 0:
            median_val = float(df[col].median())
            df[col] = df[col].fillna(median_val)
            imputed_values[col] = f"Median ({median_val:.2f})"

    # Categorical features: Impute with mode
    categorical_impute_cols = ["traffic", "weather"]
    for col in categorical_impute_cols:
        if col in df.columns and df[col].isnull().sum() > 0:
            mode_val = str(df[col].mode()[0])
            df[col] = df[col].fillna(mode_val)
            imputed_values[col] = f"Mode ('{mode_val}')"

    metrics["imputed_columns"] = imputed_values
    if verbose and imputed_values:
        print("\n--- Imputation Strategy Applied ---")
        for col, strategy in imputed_values.items():
            print(f"  - {col:<25}: Imputed missing values with {strategy}")

    # Note: Deliberately do NOT impute customer_rating and satisfaction
    unrated_count = int(df["customer_rating"].isnull().sum())
    metrics["unrated_orders_preserved"] = unrated_count
    if verbose:
        print(f"\n[!] Preserved {unrated_count} unrated orders as NaN for customer_rating & satisfaction.")
        print("    (Ethical data science practice: Never fabricate user sentiment/ratings).")

    # Step 4 & 5: Outlier Detection and Capping via IQR
    outlier_summary = {}
    cols_to_check_outliers = ["distance_km", "preparation_time_min", "actual_delivery_min", "order_value"]

    if verbose:
        print("\n--- Outlier Analysis (IQR Method: 1.5 x IQR Fences) ---")

    for col in cols_to_check_outliers:
        if col in df.columns:
            count, lower_f, upper_f, mask = detect_iqr_outliers(df, col, multiplier=1.5)
            # Cap at 1st and 99th percentiles (robust winsorization) to mitigate extreme distortions
            p01 = df[col].quantile(0.01)
            p99 = df[col].quantile(0.99)
            df[col] = df[col].clip(lower=p01, upper=p99)

            outlier_summary[col] = {
                "outliers_detected": count,
                "lower_fence": round(lower_f, 2),
                "upper_fence": round(upper_f, 2),
                "capped_lower_p01": round(p01, 2),
                "capped_upper_p99": round(p99, 2),
            }
            if verbose:
                print(f"  - {col:<22}: {count:>4} outliers detected | Fences: [{lower_f:.1f}, {upper_f:.1f}] -> Capped bounds: [{p01:.1f}, {p99:.1f}]")

    metrics["outliers"] = outlier_summary

    # Step 6: Save cleaned dataset
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        if verbose:
            print(f"\n[+] Cleaned dataset saved to: {save_path.resolve()}")

    final_shape = df.shape
    metrics["final_rows"] = final_shape[0]
    metrics["final_cols"] = final_shape[1]

    if verbose:
        print("\n" + "-" * 65)
        print("                 CLEANING SUMMARY REPORT")
        print("-" * 65)
        print(f"  Initial Records:       {initial_shape[0]:>6}")
        print(f"  Duplicates Removed:    {initial_duplicates:>6}")
        print(f"  Records Post-Cleaning: {final_shape[0]:>6}")
        print(f"  Unrated Orders Retained: {unrated_count:>6} (for unsupervised/exclusion from classifier)")
        print(f"  Total Clean Columns:   {final_shape[1]:>6}")
        print("=" * 65 + "\n")

    return df, metrics


if __name__ == "__main__":
    from src.data_loader import load_raw_data, CLEANED_DATA_PATH
    raw_df = load_raw_data()
    cleaned_df, cleaning_info = clean_dataset(raw_df, save_path=CLEANED_DATA_PATH)
