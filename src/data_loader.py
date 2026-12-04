"""
Data Loader Module
Handles path configuration, dataset loading, column validation, and synthetic prototype data generation.
"""

from pathlib import Path
from typing import Tuple, List, Optional
import numpy as np
import pandas as pd

# Define canonical project directory paths using pathlib for Windows compatibility
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"

RAW_DATA_PATH = DATA_DIR / "food_delivery_100k_raw.csv"
CLEANED_DATA_PATH = DATA_DIR / "food_delivery_100k_cleaned.csv"
MODEL_METRICS_PATH = OUTPUTS_DIR / "model_metrics.txt"
ANALYSIS_REPORT_PATH = OUTPUTS_DIR / "analysis_report.txt"
FEATURE_IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance.csv"

# Required columns expected in the dataset
REQUIRED_COLUMNS = [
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


def ensure_directories_exist() -> None:
    """Ensure data and outputs directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def validate_dataset(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate that the DataFrame contains all required columns.

    Args:
        df: Pandas DataFrame to validate.

    Returns:
        Tuple of (is_valid, missing_columns).
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    return (len(missing) == 0, missing)


def generate_prototype_dataset(
    n_samples: int = 5500,
    random_seed: int = 42,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Generate a realistic, reproducible synthetic prototype dataset for Food Delivery Analytics.

    DISCLOSURE:
    This dataset is a mathematically modeled synthetic prototype created specifically for
    academic demonstration and mid-semester coursework evaluation. It simulates realistic
    relationships, distributions, noise, missingness, and outliers.

    Args:
        n_samples: Number of records to generate (default 5,500).
        random_seed: Random seed for exact reproducibility.
        output_path: Path where the CSV should be saved.

    Returns:
        Generated pandas DataFrame.
    """
    np.random.seed(random_seed)
    ensure_directories_exist()

    # 1. Order IDs
    order_ids = [f"ORD-{10000 + i}" for i in range(n_samples)]

    # 2. Distance in km: Gamma distribution with right skew (typical urban deliveries)
    # Range: ~0.8 km to 20 km, mode around 4.5 km
    distance_km = np.round(np.random.gamma(shape=3.0, scale=1.6, size=n_samples) + 0.6, 2)
    distance_km = np.clip(distance_km, 0.8, 22.0)

    # 3. Preparation Time (min): Normal around 22 mins, range 8 to 55 min
    preparation_time_min = np.round(np.random.normal(loc=22.0, scale=6.5, size=n_samples), 1)
    preparation_time_min = np.clip(preparation_time_min, 8.0, 52.0)

    # 4. Hour of the day: realistic bimodal peaks for lunch (12-14) and dinner (19-22)
    hour_probs = np.array([
        0.01, 0.005, 0.005, 0.005, 0.005, 0.01, 0.02, 0.03,  # 00:00 - 07:00
        0.04, 0.04, 0.05, 0.07, 0.10, 0.10, 0.07, 0.04,       # 08:00 - 15:00
        0.03, 0.04, 0.06, 0.09, 0.09, 0.08, 0.05, 0.02        # 16:00 - 23:00
    ])
    hour_probs = hour_probs / hour_probs.sum()
    hours = np.random.choice(np.arange(24), size=n_samples, p=hour_probs)

    # 5. Traffic condition: influenced by hour (rush hours have more high/jam)
    traffic_conditions = []
    traffic_mult_map = {"Low": 1.0, "Medium": 1.30, "High": 1.70, "Jam": 2.20}
    traffic_multipliers = np.zeros(n_samples)

    for i, h in enumerate(hours):
        if (12 <= h <= 14) or (19 <= h <= 21):
            p = [0.10, 0.35, 0.35, 0.20]  # Peak hours
        elif 8 <= h <= 10 or 17 <= h <= 18:
            p = [0.15, 0.40, 0.35, 0.10]  # Commuter hours
        else:
            p = [0.45, 0.40, 0.12, 0.03]  # Off-peak
        chosen = np.random.choice(["Low", "Medium", "High", "Jam"], p=p)
        traffic_conditions.append(chosen)
        traffic_multipliers[i] = traffic_mult_map[chosen]

    # 6. Weather condition
    weather_types = ["Clear", "Cloudy", "Rainy", "Foggy", "Stormy"]
    weather_probs = [0.50, 0.25, 0.14, 0.08, 0.03]
    weathers = np.random.choice(weather_types, size=n_samples, p=weather_probs)
    weather_mult_map = {"Clear": 1.0, "Cloudy": 1.05, "Rainy": 1.35, "Foggy": 1.20, "Stormy": 1.60}
    weather_multipliers = np.array([weather_mult_map[w] for w in weathers])

    # 7. Number of items
    number_of_items = np.random.choice(
        np.arange(1, 11),
        size=n_samples,
        p=[0.22, 0.28, 0.20, 0.12, 0.08, 0.04, 0.03, 0.015, 0.01, 0.005],
    )

    # 8. Order value in INR / Currency (base order + items * avg cost + random variation)
    order_value = np.round(120.0 + (number_of_items * 135.0) + np.random.exponential(scale=110.0, size=n_samples), 2)
    order_value = np.clip(order_value, 100.0, 3500.0)

    # 9. Ratings for Restaurant and Courier (bounded between 3.0 and 5.0)
    restaurant_rating = np.round(np.clip(np.random.normal(loc=4.15, scale=0.45, size=n_samples), 3.0, 5.0), 1)
    courier_rating = np.round(np.clip(np.random.normal(loc=4.35, scale=0.40, size=n_samples), 3.0, 5.0), 1)

    # 10. Actual Delivery Time:
    # Model: preparation_time + transit_time + noise
    # Base transit speed ~ 2.4 min per km in Low traffic and Clear weather
    transit_time = (distance_km * 2.35 * traffic_multipliers * weather_multipliers)
    operational_noise = np.random.normal(loc=2.0, scale=2.5, size=n_samples)
    actual_delivery_min = np.round(preparation_time_min + transit_time + operational_noise, 1)
    # Ensure realistic lower bound (at least 12 min)
    actual_delivery_min = np.clip(actual_delivery_min, 12.0, 110.0)

    # 11. Estimated Delivery Time (Platform's algorithmic estimate):
    # Standard platform formula: prep estimate (avg 20) + distance * 3.0 min/km + buffer
    # Sometimes platforms underestimate during adverse weather/traffic
    estimated_delivery_min = np.round(
        preparation_time_min * 0.95 + (distance_km * 3.1) + 4.0 + np.random.normal(0, 1.8, size=n_samples),
        1,
    )
    estimated_delivery_min = np.clip(estimated_delivery_min, 15.0, 95.0)

    # 12. Customer Rating (1 to 5):
    # Strongly influenced by punctuality delay (actual - estimated), total delivery time,
    # food prep quality (restaurant rating), and courier rating.
    delay = actual_delivery_min - estimated_delivery_min
    
    # Latent satisfaction score
    latent_score = (
        4.6
        - 0.055 * np.maximum(0, delay)          # penalty for delay
        - 0.020 * np.maximum(0, actual_delivery_min - 35)  # penalty for excessive delivery time
        + 0.25 * (restaurant_rating - 4.0)      # restaurant quality impact
        + 0.30 * (courier_rating - 4.0)         # courier attitude impact
        + np.random.normal(0, 0.40, size=n_samples) # customer individuality
    )

    customer_rating = np.round(np.clip(latent_score, 1.0, 5.0)).astype(int)

    # 13. Satisfaction target:
    # 'Satisfied' if rating >= 4, else 'Not Satisfied'
    satisfaction = np.where(customer_rating >= 4, "Satisfied", "Not Satisfied").astype(object)

    # Convert customer_rating to float to allow realistic missingness
    customer_rating_series = customer_rating.astype(float)

    # 14. Inject realistic data flaws to demonstrate data cleaning:
    # a) Missing values in customer_rating & satisfaction (~12% unrated orders)
    unrated_mask = np.random.rand(n_samples) < 0.12
    customer_rating_series[unrated_mask] = np.nan
    satisfaction[unrated_mask] = np.nan

    # b) Missing values in numerical operational features (~1.5%)
    prep_na_mask = np.random.rand(n_samples) < 0.015
    preparation_time_min_series = preparation_time_min.copy()
    preparation_time_min_series[prep_na_mask] = np.nan

    dist_na_mask = np.random.rand(n_samples) < 0.012
    distance_km_series = distance_km.copy()
    distance_km_series[dist_na_mask] = np.nan

    courier_na_mask = np.random.rand(n_samples) < 0.018
    courier_rating_series = courier_rating.copy()
    courier_rating_series[courier_na_mask] = np.nan

    order_val_na_mask = np.random.rand(n_samples) < 0.010
    order_val_series = order_value.copy()
    order_val_series[order_val_na_mask] = np.nan

    # c) Missing values in categorical features (~1.5%)
    traffic_series = pd.Series(traffic_conditions, dtype=object)
    traffic_na_mask = np.random.rand(n_samples) < 0.015
    traffic_series[traffic_na_mask] = np.nan

    weather_series = pd.Series(weathers, dtype=object)
    weather_na_mask = np.random.rand(n_samples) < 0.015
    weather_series[weather_na_mask] = np.nan

    # Assemble base DataFrame
    df = pd.DataFrame({
        "order_id": order_ids,
        "distance_km": distance_km_series,
        "preparation_time_min": preparation_time_min_series,
        "traffic": traffic_series,
        "weather": weather_series,
        "hour": hours,
        "number_of_items": number_of_items,
        "order_value": order_val_series,
        "restaurant_rating": restaurant_rating,
        "courier_rating": courier_rating_series,
        "estimated_delivery_min": estimated_delivery_min,
        "actual_delivery_min": actual_delivery_min,
        "customer_rating": customer_rating_series,
        "satisfaction": satisfaction,
    })

    # d) Duplicate records: inject duplicates (~0.5%, e.g., 500 on 100k rows) to test deduplication pipeline
    n_dups = 500 if n_samples >= 50000 else min(30, n_samples)
    dup_indices = np.random.choice(n_samples, size=n_dups, replace=False)
    dup_rows = df.iloc[dup_indices].copy()
    df = pd.concat([df, dup_rows], ignore_index=True)

    if output_path is not None:
        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target_path, index=False)
    return df


def load_raw_data() -> pd.DataFrame:
    """
    Load the raw synthetic dataset (100,500 raw records -> 100,000 cleaned).
    If the file does not exist or has an incomplete fixture size, automatically generate it.
    Validates required columns and returns the DataFrame.
    """
    ensure_directories_exist()
    if not RAW_DATA_PATH.exists():
        print(f"[!] Raw dataset not found at {RAW_DATA_PATH}.")
        print("[*] Generating reproducible 1-lakh synthetic dataset (100,000 base + 500 duplicates, seed=42)...")
        df = generate_prototype_dataset(n_samples=100000, random_seed=42, output_path=RAW_DATA_PATH)
        print(f"[+] Synthetic 100k dataset successfully generated and saved to: {RAW_DATA_PATH}")
    else:
        df = pd.read_csv(RAW_DATA_PATH)
        # Safeguard: if dataset was accidentally truncated by a test fixture, regenerate full dataset
        if len(df) < 1000:
            print(f"[*] Restoring full 1-lakh synthetic dataset (100,000 base + 500 duplicates, seed=42)...")
            df = generate_prototype_dataset(n_samples=100000, random_seed=42, output_path=RAW_DATA_PATH)

    is_valid, missing_cols = validate_dataset(df)
    if not is_valid:
        raise ValueError(
            f"Dataset at {RAW_DATA_PATH} is missing required columns: {missing_cols}. "
            f"Expected schema: {REQUIRED_COLUMNS}"
        )

    return df


def load_cleaned_data() -> pd.DataFrame:
    """
    Load the cleaned prototype dataset.
    If the cleaned file does not exist, trigger the data cleaning pipeline first.
    """
    ensure_directories_exist()
    if not CLEANED_DATA_PATH.exists():
        print(f"[!] Cleaned dataset not found at {CLEANED_DATA_PATH}.")
        print("[*] Invoking data cleaning pipeline to generate cleaned dataset...")
        # Import dynamically to avoid circular import
        from src.data_cleaning import clean_dataset
        df_raw = load_raw_data()
        df_cleaned, _ = clean_dataset(df_raw, save_path=CLEANED_DATA_PATH)
        return df_cleaned
    
    df = pd.read_csv(CLEANED_DATA_PATH)
    is_valid, missing_cols = validate_dataset(df)
    if not is_valid:
        raise ValueError(
            f"Cleaned dataset at {CLEANED_DATA_PATH} is missing required columns: {missing_cols}"
        )
    return df
