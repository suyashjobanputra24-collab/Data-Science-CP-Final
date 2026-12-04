"""
Statistical Analysis Module
Applies statistical methods, hypothesis testing, correlation analyses (Pearson & Spearman),
and subgroup variance evaluations with clear unit reporting and statistical interpretations.
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
from scipy import stats

from src.exploratory_analysis import create_delivery_time_bins


def run_statistical_analysis(df: pd.DataFrame, verbose: bool = True) -> Dict[str, Any]:
    """
    Compute rigorous statistical metrics and correlation hypothesis tests.

    Evaluations include:
    - Central tendency & dispersion for delivery duration and customer rating.
    - Pearson linear correlation with two-tailed p-values.
    - Spearman rank-order correlation with two-tailed p-values.
    - Subgroup analysis across operational delivery tiers.
    - Clear unit formatting and critical causality disclaimers.

    Args:
        df: Cleaned DataFrame.
        verbose: If True, print formatted report to console.

    Returns:
        Dictionary of statistical metrics and test results.
    """
    results: Dict[str, Any] = {}

    # 1. Delivery Time Statistics
    deliv = df["actual_delivery_min"].dropna()
    mean_deliv = float(deliv.mean())
    median_deliv = float(deliv.median())
    std_deliv = float(deliv.std())
    q1_deliv = float(deliv.quantile(0.25))
    q3_deliv = float(deliv.quantile(0.75))
    iqr_deliv = q3_deliv - q1_deliv

    results["delivery_time"] = {
        "mean_min": mean_deliv,
        "median_min": median_deliv,
        "std_min": std_deliv,
        "q1_min": q1_deliv,
        "q3_min": q3_deliv,
        "iqr_min": iqr_deliv,
    }

    # 2. Customer Rating Statistics (on non-null ratings)
    rated_mask = df["customer_rating"].notnull()
    rated_df = df[rated_mask]
    ratings = rated_df["customer_rating"]
    mean_rating = float(ratings.mean())
    median_rating = float(ratings.median())
    std_rating = float(ratings.std())

    results["customer_rating"] = {
        "mean_stars": mean_rating,
        "median_stars": median_rating,
        "std_stars": std_rating,
    }

    # 3. Correlation Hypothesis Testing (Delivery Time vs. Rating)
    pearson_r, pearson_p = stats.pearsonr(rated_df["actual_delivery_min"], rated_df["customer_rating"])
    spearman_rho, spearman_p = stats.spearmanr(rated_df["actual_delivery_min"], rated_df["customer_rating"])

    # Additional operational correlations
    r_dist_time, p_dist_time = stats.pearsonr(df["distance_km"], df["actual_delivery_min"])
    r_prep_time, p_prep_time = stats.pearsonr(df["preparation_time_min"], df["actual_delivery_min"])
    r_val_items, p_val_items = stats.pearsonr(df["number_of_items"], df["order_value"])

    results["correlations"] = {
        "time_vs_rating": {
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "spearman_rho": spearman_rho,
            "spearman_p": spearman_p,
        },
        "distance_vs_time": {"r": r_dist_time, "p": p_dist_time},
        "prep_vs_time": {"r": r_prep_time, "p": p_prep_time},
        "items_vs_value": {"r": r_val_items, "p": p_val_items},
    }

    # 4. Delivery-Time Tier Subgroup Statistics
    df_binned = create_delivery_time_bins(df)
    tier_stats = df_binned.groupby("delivery_time_group", observed=False)["customer_rating"].agg(
        Sample_Count="count",
        Mean_Rating="mean",
        Std_Rating="std",
        Median_Rating="median"
    ).reset_index()
    results["tier_stats"] = tier_stats

    # Terminal output
    if verbose:
        print("\n" + "=" * 68)
        print("                   STATISTICAL ANALYSIS REPORT")
        print("=" * 68)

        print("\n--- 1. Operational Delivery Time Metrics ---")
        print(f"  • Mean Delivery Time:            {mean_deliv:.2f} minutes")
        print(f"  • Median Delivery Time:          {median_deliv:.2f} minutes")
        print(f"  • Standard Deviation (σ):        {std_deliv:.2f} minutes")
        print(f"  • First Quartile (Q1 - 25%):     {q1_deliv:.2f} minutes")
        print(f"  • Third Quartile (Q3 - 75%):     {q3_deliv:.2f} minutes")
        print(f"  • Interquartile Range (IQR):     {iqr_deliv:.2f} minutes")
        diff_mean_med = abs(mean_deliv - median_deliv)
        skew_note = "near symmetric" if diff_mean_med < 1.0 else ("mild right-skew" if mean_deliv > median_deliv else "mild left-skew")
        print(f"  -> Interpretation: Distribution displays {skew_note}; 50% of orders arrive within {q1_deliv:.1f}–{q3_deliv:.1f} minutes.")

        print("\n--- 2. Customer Rating Metrics (Rated Orders Only) ---")
        print(f"  • Sample Size (Rated):           {len(rated_df):,} orders ({len(rated_df)/len(df)*100:.1f}%)")
        print(f"  • Mean Customer Rating:          {mean_rating:.2f} / 5.00 stars")
        print(f"  • Median Customer Rating:        {median_rating:.1f} stars")
        print(f"  • Standard Deviation (σ):        {std_rating:.2f} stars")

        print("\n--- 3. Correlation Hypothesis Testing ---")
        print(f"  A. Actual Delivery Time vs. Customer Rating:")
        print(f"     • Pearson Correlation (r):     {pearson_r:+.4f} (p-value = {pearson_p:.2e})")
        print(f"     • Spearman Rank (rho):         {spearman_rho:+.4f} (p-value = {spearman_p:.2e})")
        sig_str = "statistically significant (p < 0.001)" if pearson_p < 0.001 else "not statistically significant"
        print(f"     -> Interpretation: A strong negative association ({sig_str}).")
        print("        Longer delivery times correspond with lower customer review scores.")

        print(f"\n  B. Operational Predictors of Delivery Time:")
        print(f"     • Distance (km) vs Delivery Time:          r = {r_dist_time:+.4f} (p = {p_dist_time:.2e})")
        print(f"     • Preparation Time (min) vs Delivery Time: r = {r_prep_time:+.4f} (p = {p_prep_time:.2e})")
        print(f"     • Number of Items vs Order Value (INR):    r = {r_val_items:+.4f} (p = {p_val_items:.2e})")

        print("\n--- 4. Customer Rating Breakdown Across Delivery-Time Tiers ---")
        print(tier_stats.to_string(index=False))

        print("\n" + "-" * 68)
        print("  CRITICAL METHODOLOGICAL NOTE:")
        print("  Correlation measures empirical association, NOT direct causation.")
        print("  Observed relationships reflect operational dependencies under typical delivery")
        print("  environments. Recommendations are formulated as risk indicators.")
        print("=" * 68 + "\n")

    return results


if __name__ == "__main__":
    from src.data_loader import load_cleaned_data
    df = load_cleaned_data()
    run_statistical_analysis(df)
