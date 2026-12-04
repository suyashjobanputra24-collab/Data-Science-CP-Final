"""
Exploratory Data Analysis (EDA) Module
Calculates descriptive statistics, distribution metrics, subgroup aggregates,
and generates publication-quality data visualization figures.
"""

from pathlib import Path
from typing import Dict, Any, List
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend suitable for terminal execution
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from src.data_loader import CHARTS_DIR, ensure_directories_exist


def compute_comprehensive_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean, median, mode, range, variance, std dev, Q1, Q3, and IQR
    for all continuous numerical columns in the dataset.
    """
    numeric_cols = [
        "distance_km",
        "preparation_time_min",
        "number_of_items",
        "order_value",
        "restaurant_rating",
        "courier_rating",
        "estimated_delivery_min",
        "actual_delivery_min",
        "customer_rating",
    ]
    numeric_cols = [col for col in numeric_cols if col in df.columns]

    stats_list = []
    for col in numeric_cols:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        q2 = series.median()
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        col_min = series.min()
        col_max = series.max()
        val_range = col_max - col_min
        mode_val = series.mode().iloc[0] if not series.mode().empty else np.nan

        stats_list.append({
            "Variable": col,
            "Count": int(len(series)),
            "Mean": round(float(series.mean()), 2),
            "Median": round(float(q2), 2),
            "Mode": round(float(mode_val), 2),
            "Std Dev": round(float(series.std()), 2),
            "Variance": round(float(series.var()), 2),
            "Min": round(float(col_min), 2),
            "Max": round(float(col_max), 2),
            "Range": round(float(val_range), 2),
            "Q1 (25%)": round(float(q1), 2),
            "Q3 (75%)": round(float(q3), 2),
            "IQR": round(float(iqr), 2),
        })

    return pd.DataFrame(stats_list)


def create_delivery_time_bins(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create operational delivery time bins to evaluate performance tiers.
    """
    df = df.copy()
    bins = [0, 25, 35, 45, np.inf]
    labels = ["Quick (<25 min)", "Standard (25-35 min)", "Moderate (35-45 min)", "Delayed (>45 min)"]
    df["delivery_time_group"] = pd.cut(df["actual_delivery_min"], bins=bins, labels=labels)
    return df


def generate_eda_charts(df: pd.DataFrame) -> List[Path]:
    """
    Generate and save the required EDA visual plots:
    1. Delivery time histogram (with KDE)
    2. Delivery time boxplot
    3. Distance vs actual delivery time scatter plot
    4. Delivery time vs customer rating scatter/strip plot
    5. Customer rating distribution
    6. Correlation heatmap
    7. Average rating by delivery-time group bar chart
    """
    ensure_directories_exist()
    saved_charts: List[Path] = []
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({"font.size": 11, "figure.autolayout": True})

    # Chart 1: Delivery time histogram
    p1 = CHARTS_DIR / "delivery_time_histogram.png"
    plt.figure(figsize=(9, 5))
    sns.histplot(df["actual_delivery_min"], kde=True, color="#2b5c8f", bins=35)
    plt.axvline(df["actual_delivery_min"].mean(), color="#d9534f", linestyle="--", linewidth=2, label=f"Mean: {df['actual_delivery_min'].mean():.1f} min")
    plt.axvline(df["actual_delivery_min"].median(), color="#5cb85c", linestyle=":", linewidth=2, label=f"Median: {df['actual_delivery_min'].median():.1f} min")
    plt.title("Distribution of Actual Delivery Times", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Actual Delivery Time (minutes)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.legend(frameon=True)
    plt.savefig(p1, dpi=300)
    plt.close()
    saved_charts.append(p1)

    # Chart 2: Delivery time boxplot
    p2 = CHARTS_DIR / "delivery_time_boxplot.png"
    plt.figure(figsize=(8, 4.5))
    sns.boxplot(x=df["actual_delivery_min"], color="#4a90e2", flierprops={"marker": "o", "color": "#d9534f", "markersize": 4})
    plt.title("Boxplot of Actual Delivery Time (Outlier & Quartile Analysis)", fontsize=13, fontweight="bold", pad=10)
    plt.xlabel("Delivery Time (minutes)", fontsize=12)
    plt.savefig(p2, dpi=300)
    plt.close()
    saved_charts.append(p2)

    # Chart 3: Distance vs Actual Delivery Time Scatter Plot
    p3 = CHARTS_DIR / "distance_vs_delivery_time.png"
    plt.figure(figsize=(9, 5.5))
    sns.scatterplot(data=df, x="distance_km", y="actual_delivery_min", hue="traffic", alpha=0.6, palette="Set1")
    sns.regplot(data=df, x="distance_km", y="actual_delivery_min", scatter=False, color="black", line_kws={"linestyle": "--", "linewidth": 2})
    plt.title("Delivery Distance vs. Actual Delivery Time across Traffic Levels", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Distance (km)", fontsize=12)
    plt.ylabel("Actual Delivery Time (minutes)", fontsize=12)
    plt.legend(title="Traffic Level", frameon=True)
    plt.savefig(p3, dpi=300)
    plt.close()
    saved_charts.append(p3)

    # Chart 4: Actual Delivery Time vs Customer Rating
    rated_df = df.dropna(subset=["customer_rating"]).copy()
    p4 = CHARTS_DIR / "delivery_time_vs_customer_rating.png"
    plt.figure(figsize=(9, 5.5))
    sns.boxplot(data=rated_df, x="customer_rating", y="actual_delivery_min", hue="customer_rating", palette="Blues_r", legend=False)
    sns.stripplot(data=rated_df, x="customer_rating", y="actual_delivery_min", color="black", alpha=0.15, jitter=0.25, size=3)
    plt.title("Actual Delivery Time by Customer Rating Tier", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Customer Rating (1 to 5 Stars)", fontsize=12)
    plt.ylabel("Actual Delivery Time (minutes)", fontsize=12)
    plt.savefig(p4, dpi=300)
    plt.close()
    saved_charts.append(p4)

    # Chart 5: Customer Rating Distribution
    p5 = CHARTS_DIR / "customer_rating_distribution.png"
    plt.figure(figsize=(8, 5))
    rating_counts = rated_df["customer_rating"].value_counts().sort_index()
    colors = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#27ae60"]
    bars = plt.bar([str(int(r)) for r in rating_counts.index], rating_counts.values, color=colors, edgecolor="black", width=0.6)
    plt.title("Customer Rating Distribution (Excluding Unrated Orders)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Rating Stars", fontsize=12)
    plt.ylabel("Count of Orders", fontsize=12)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, h + 20, f"{h} ({h/len(rated_df):.1%})", ha="center", va="bottom", fontsize=10)
    plt.savefig(p5, dpi=300)
    plt.close()
    saved_charts.append(p5)

    # Chart 6: Correlation Heatmap
    p6 = CHARTS_DIR / "correlation_heatmap.png"
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(10, 8))
    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, mask=mask, cbar_kws={"label": "Pearson Correlation (r)"}, square=True, linewidths=0.5)
    plt.title("Correlation Matrix of Numerical Features", fontsize=14, fontweight="bold", pad=14)
    plt.savefig(p6, dpi=300)
    plt.close()
    saved_charts.append(p6)

    # Chart 7: Average Rating by Delivery Time Group
    df_binned = create_delivery_time_bins(df)
    group_ratings = df_binned.groupby("delivery_time_group", observed=False)["customer_rating"].agg(["mean", "count"]).dropna()
    p7 = CHARTS_DIR / "avg_rating_by_delivery_group.png"
    plt.figure(figsize=(9, 5))
    bars = plt.bar(group_ratings.index.astype(str), group_ratings["mean"], color="#3498db", edgecolor="#2980b9", width=0.55)
    plt.title("Average Customer Rating Across Delivery Time Intervals", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Delivery Time Group", fontsize=12)
    plt.ylabel("Mean Rating (1-5 scale)", fontsize=12)
    plt.ylim(0, 5.2)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, h + 0.08, f"{h:.2f} stars", ha="center", va="bottom", fontsize=11, fontweight="bold")
    plt.axhline(df["customer_rating"].mean(), color="red", linestyle="--", label=f"Overall Mean: {df['customer_rating'].mean():.2f}")
    plt.legend(loc="upper right")
    plt.savefig(p7, dpi=300)
    plt.close()
    saved_charts.append(p7)

    return saved_charts


def run_exploratory_analysis(df: pd.DataFrame, verbose: bool = True) -> Dict[str, Any]:
    """
    Run the full exploratory data analysis pipeline and print comprehensive terminal summaries.
    """
    if verbose:
        print("\n" + "=" * 65)
        print("               EXPLORATORY DATA ANALYSIS (EDA)")
        print("=" * 65)

    # 1. Dataset Dimensions and Data Types
    if verbose:
        print("\n--- 1. Dataset Overview ---")
        print(f"Total Rows:     {df.shape[0]:,}")
        print(f"Total Columns:  {df.shape[1]}")
        print(f"Duplicates:     {df.duplicated().sum()}")
        print("\nColumn Data Types and Null Counts:")
        info_df = pd.DataFrame({
            "Column": df.columns,
            "Dtype": df.dtypes.astype(str),
            "Non-Null Count": df.notnull().sum(),
            "Null Count": df.isnull().sum(),
        })
        print(info_df.to_string(index=False))

    # 2. Comprehensive Descriptive Statistics
    desc_stats = compute_comprehensive_descriptive_stats(df)
    if verbose:
        print("\n--- 2. Comprehensive Descriptive Statistics ---")
        print(desc_stats.to_string(index=False))

    # 3. Delivery Time Distribution Metrics
    deliv_series = df["actual_delivery_min"].dropna()
    if verbose:
        print("\n--- 3. Delivery Time Distribution Highlights ---")
        print(f"  • Mean Delivery Time:      {deliv_series.mean():.2f} min")
        print(f"  • Median Delivery Time:    {deliv_series.median():.2f} min")
        print(f"  • Standard Deviation:      {deliv_series.std():.2f} min")
        print(f"  • Interquartile Range:     {deliv_series.quantile(0.75) - deliv_series.quantile(0.25):.2f} min (Q1={deliv_series.quantile(0.25):.1f}, Q3={deliv_series.quantile(0.75):.1f})")
        print(f"  • Min / Max Recorded:      {deliv_series.min():.1f} min / {deliv_series.max():.1f} min")

    # 4. Satisfaction & Rating Distributions
    rated_df = df.dropna(subset=["customer_rating"])
    if verbose:
        print("\n--- 4. Customer Rating and Satisfaction Breakdown ---")
        print(f"  • Rated Orders:            {len(rated_df):,} / {len(df):,} ({len(rated_df)/len(df)*100:.1f}%)")
        print(f"  • Unrated Orders:          {df['customer_rating'].isnull().sum():,} (retained as NaN)")
        print(f"  • Mean Customer Rating:    {rated_df['customer_rating'].mean():.2f} / 5.0")
        
        sat_counts = rated_df["satisfaction"].value_counts()
        print("\nSatisfaction Class Distribution:")
        for label, count in sat_counts.items():
            print(f"    - {label:<15}: {count:>5} orders ({count/len(rated_df)*100:.1f}%)")

    # 5. Average Rating by Delivery Time Bins
    df_binned = create_delivery_time_bins(df)
    binned_summary = df_binned.groupby("delivery_time_group", observed=False)["customer_rating"].agg(
        Mean_Rating="mean",
        Order_Count="count"
    ).reset_index()
    if verbose:
        print("\n--- 5. Average Rating by Delivery-Time Tier ---")
        print(binned_summary.to_string(index=False))

    # 6. Operational Feature Relationships
    if verbose:
        print("\n--- 6. Key Operational Relationships ---")
        corr_dist_time = df["distance_km"].corr(df["actual_delivery_min"])
        corr_prep_time = df["preparation_time_min"].corr(df["actual_delivery_min"])
        corr_time_rating = rated_df["actual_delivery_min"].corr(rated_df["customer_rating"])
        print(f"  • Correlation (Distance vs. Actual Delivery Time):         r = {corr_dist_time:+.3f}")
        print(f"  • Correlation (Preparation Time vs. Actual Delivery Time): r = {corr_prep_time:+.3f}")
        print(f"  • Correlation (Actual Delivery Time vs. Customer Rating):  r = {corr_time_rating:+.3f}")

    # 7. Generate and Save Charts
    if verbose:
        print("\n--- 7. Generating Visual Analytics Charts ---")
    charts = generate_eda_charts(df)
    if verbose:
        for chart_path in charts:
            print(f"  [✓] Saved: {chart_path.resolve()}")
        print("=" * 65 + "\n")

    return {
        "descriptive_stats": desc_stats,
        "binned_summary": binned_summary,
        "saved_charts": charts,
    }


if __name__ == "__main__":
    from src.data_loader import load_cleaned_data
    df = load_cleaned_data()
    run_exploratory_analysis(df)
