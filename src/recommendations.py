"""
Recommendations Engine & Comprehensive Reporting Module
Translates empirical analysis findings and model inferences into transparent,
rule-based operational recommendations. Generates analysis_report.txt.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from src.data_loader import ANALYSIS_REPORT_PATH, ensure_directories_exist
from src.exploratory_analysis import create_delivery_time_bins


def generate_empirical_recommendations(df: pd.DataFrame, verbose: bool = True) -> List[Dict[str, str]]:
    """
    Extract dynamic operational thresholds and generate evidence-backed recommendations
    derived directly from the empirical dataset.
    """
    recommendations = []

    # 1. Estimation Bias Analysis (Underestimation vs Overestimation)
    if "estimated_delivery_min" in df.columns and "actual_delivery_min" in df.columns:
        delay_diff = df["actual_delivery_min"] - df["estimated_delivery_min"]
        underestimated_pct = float((delay_diff > 0).mean() * 100)
        severe_delay_pct = float((delay_diff > 10).mean() * 100)
        avg_delay = float(delay_diff.mean())

        rec1 = {
            "title": "Recalibrate Algorithmic Delivery Time Estimates",
            "evidence": (
                f"Platform algorithm underestimates actual delivery times in {underestimated_pct:.1f}% of orders "
                f"(average discrepancy: {avg_delay:+.1f} minutes; severe delays >10 min occur in {severe_delay_pct:.1f}% of orders)."
            ),
            "recommendation": (
                "Introduce dynamic buffer adjustments in dispatch ETA calculations, especially during adverse conditions, "
                "to align customer expectations and prevent post-delivery rating penalties."
            ),
        }
        recommendations.append(rec1)

    # 2. Kitchen Preparation Time Bottlenecks
    if "preparation_time_min" in df.columns:
        p75_prep = float(df["preparation_time_min"].quantile(0.75))
        p90_prep = float(df["preparation_time_min"].quantile(0.90))
        high_prep_orders = df[df["preparation_time_min"] > p75_prep]
        high_prep_avg_delivery = float(high_prep_orders["actual_delivery_min"].mean())

        rec2 = {
            "title": "Establish Kitchen Preparation Time SLAs and Real-Time Alerts",
            "evidence": (
                f"Orders with preparation times in the upper quartile (> {p75_prep:.1f} minutes) result in an average "
                f"total delivery time of {high_prep_avg_delivery:.1f} minutes, accounting for prolonged order lifecycle."
            ),
            "recommendation": (
                f"Deploy merchant terminal prompts for kitchen queues exceeding {p75_prep:.0f} minutes and optimize courier "
                "dispatch timing so couriers do not idle at the merchant premises during food preparation."
            ),
        }
        recommendations.append(rec2)

    # 3. Adverse Weather and Traffic Operational Protocols
    if "traffic" in df.columns and "weather" in df.columns:
        jam_weather_df = df[(df["traffic"] == "Jam") | (df["weather"].isin(["Stormy", "Rainy"]))]
        normal_df = df[(df["traffic"] == "Low") & (df["weather"] == "Clear")]
        
        jam_avg_time = float(jam_weather_df["actual_delivery_min"].mean()) if not jam_weather_df.empty else 0.0
        norm_avg_time = float(normal_df["actual_delivery_min"].mean()) if not normal_df.empty else 0.0
        time_diff = jam_avg_time - norm_avg_time

        rec3 = {
            "title": "Implement Weather and Traffic Surge Routing & Buffer Protocols",
            "evidence": (
                f"Deliveries during Severe Weather (Stormy/Rainy) or Traffic Jams average {jam_avg_time:.1f} minutes, "
                f"representing an operational increase of +{time_diff:.1f} minutes over baseline conditions ({norm_avg_time:.1f} min)."
            ),
            "recommendation": (
                "Temporarily restrict maximum delivery geofence radius during active Stormy weather or gridlock traffic, "
                "and expand rider dispatch radius to incentivize proximate riders."
            ),
        }
        recommendations.append(rec3)

    # 4. Satisfaction Decay Thresholds
    rated_df = df.dropna(subset=["customer_rating"])
    if not rated_df.empty:
        df_binned = create_delivery_time_bins(rated_df)
        binned_ratings = df_binned.groupby("delivery_time_group", observed=False)["customer_rating"].mean().to_dict()
        
        quick_rating = binned_ratings.get("Quick (<25 min)", 0.0)
        delayed_rating = binned_ratings.get("Delayed (>45 min)", 0.0)
        drop = quick_rating - delayed_rating

        rec4 = {
            "title": "Safeguard the 35-Minute Customer Satisfaction Threshold",
            "evidence": (
                f"Customer satisfaction displays a steep drop from {quick_rating:.2f} stars for Quick deliveries (<25 min) "
                f"down to {delayed_rating:.2f} stars for Delayed deliveries (>45 min) — a net drop of {drop:.2f} rating points."
            ),
            "recommendation": (
                "Prioritize routing algorithms to keep total delivery times under 35 minutes wherever feasible. "
                "Orders projected to exceed 40 minutes should trigger automated customer status transparency notifications."
            ),
        }
        recommendations.append(rec4)

    # 5. Pre-dispatch Dissatisfaction Risk Prioritization
    rec5 = {
        "title": "Deploy Proactive Dispatch Prioritization for High-Risk Orders",
        "evidence": (
            "The Random Forest classification model can predict satisfaction risk using pre-dispatch variables "
            "(preparation time, distance, traffic, and merchant rating) without requiring post-delivery ratings."
        ),
        "recommendation": (
            "Flag orders categorized with high dissatisfaction risk at checkout/kitchen acceptance. Assign top-tier couriers "
            "or direct-express routes to mitigate potential delivery delays before they occur."
        ),
    }
    recommendations.append(rec5)

    if verbose:
        print("\n" + "=" * 68)
        print("          DATA-DRIVEN OPERATIONAL RECOMMENDATIONS")
        print("=" * 68)
        for i, rec in enumerate(recommendations, 1):
            print(f"\n{i}. {rec['title'].upper()}")
            print(f"   • Empirical Evidence: {rec['evidence']}")
            print(f"   • Actionable Strategy: {rec['recommendation']}")

        print("\n" + "-" * 68)
        print("METHODOLOGICAL DISCLAIMER:")
        print("All recommendations represent empirical operational patterns from the dataset.")
        print("Correlation does not establish causality; operational interventions should be")
        print("validated through controlled A/B testing before enterprise-wide rollout.")
        print("=" * 68 + "\n")

    return recommendations


def generate_comprehensive_analysis_report(
    df: pd.DataFrame,
    reg_results: Dict[str, Any],
    clf_results: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> Path:
    """
    Consolidate all analytical phases, metrics, statistical tests, and recommendations
    into a structured text report (outputs/analysis_report.txt).
    """
    ensure_directories_exist()
    target_path = output_path or ANALYSIS_REPORT_PATH
    recs = generate_empirical_recommendations(df, verbose=False)

    rated_df = df.dropna(subset=["customer_rating"])
    unrated_count = len(df) - len(rated_df)

    report_lines = [
        "================================================================================",
        " FOOD DELIVERY TIME & CUSTOMER SATISFACTION ANALYTICS — COMPREHENSIVE REPORT",
        " Course Project: Mid-Sem Review-2 | Computer Engineering Data Science",
        "================================================================================",
        "\n1. PROJECT OVERVIEW & DATASET AUDIT",
        f"  • Total Dataset Records:            {len(df):,}",
        f"  • Total Feature Columns:            {df.shape[1]}",
        f"  • Rated Customer Records:           {len(rated_df):,} ({len(rated_df)/len(df)*100:.1f}%)",
        f"  • Unrated Records Retained (NaN):   {unrated_count:,} ({unrated_count/len(df)*100:.1f}%)",
        f"  • Delivery Time Mean:               {df['actual_delivery_min'].mean():.2f} min (Median: {df['actual_delivery_min'].median():.2f} min)",
        f"  • Delivery Time Std Dev (σ):        {df['actual_delivery_min'].std():.2f} min (IQR: {df['actual_delivery_min'].quantile(0.75) - df['actual_delivery_min'].quantile(0.25):.2f} min)",
        f"  • Customer Rating Mean:             {rated_df['customer_rating'].mean():.2f} / 5.00 stars",
        "\n2. DATA CLEANING & REPRODUCIBILITY MEASURES",
        "  • Imputation Strategy: Numerical missing values imputed using column median.",
        "  • Mode Imputation: Applied to categorical attributes (traffic, weather).",
        "  • Sentiment Integrity: Customer ratings/satisfaction missing values strictly preserved as NaN.",
        "  • Outlier Treatment: IQR detection with 1st/99th percentile winsorization.",
        "\n3. MULTIPLE LINEAR REGRESSION (DELIVERY TIME PREDICTION)",
        "  • Target: actual_delivery_min",
        "  • Pipeline: StandardScaler + OneHotEncoder -> LinearRegression",
        f"  • Mean Absolute Error (MAE):        {reg_results.get('mae', 0.0):.2f} minutes",
        f"  • Root Mean Squared Error (RMSE):   {reg_results.get('rmse', 0.0):.2f} minutes",
        f"  • Coefficient of Determination (R²): {reg_results.get('r2', 0.0):.4f} ({reg_results.get('r2', 0.0)*100:.2f}% variance explained)",
        "  • Zero-Leakage Guarantee: Preprocessing fitted exclusively on training split.",
        "\n4. RANDOM FOREST CLASSIFICATION (CUSTOMER SATISFACTION)",
        "  • Target: satisfaction ('Satisfied' [>=4] vs 'Not Satisfied' [<=3])",
        f"  • Model Accuracy:                   {clf_results.get('accuracy', 0.0):.4f} ({clf_results.get('accuracy', 0.0)*100:.2f}%)",
        f"  • Precision:                        {clf_results.get('precision', 0.0):.4f}",
        f"  • Recall:                           {clf_results.get('recall', 0.0):.4f}",
        f"  • F1-Score:                         {clf_results.get('f1', 0.0):.4f}",
        "  • Data Leakage Prevention: Excluded post-order variables (actual_delivery_min, customer_rating).",
        "\n5. TOP PREDICTIVE FACTORS (FEATURE IMPORTANCE)",
    ]

    if "feature_importances" in clf_results and isinstance(clf_results["feature_importances"], pd.DataFrame):
        for idx, row in clf_results["feature_importances"].head(5).iterrows():
            report_lines.append(f"  {idx+1}. {row['Feature']:<28}: {row['Importance']:.4f}")

    report_lines.extend([
        "\n6. ACTIONABLE OPERATIONAL RECOMMENDATIONS",
    ])
    for i, r in enumerate(recs, 1):
        report_lines.append(f"\n  [{i}] {r['title']}")
        report_lines.append(f"      Evidence:       {r['evidence']}")
        report_lines.append(f"      Recommendation: {r['recommendation']}")

    report_lines.extend([
        "\n7. METHODOLOGICAL & SIMULATION DISCLOSURE",
        "  • This report is based on a reproducible synthetic prototype dataset (5,500 records, seed=42)",
        "    simulating urban food delivery logistics for academic evaluation.",
        "  • Empirical correlations indicate statistical associations, not established causation.",
        "================================================================================",
    ])

    report_content = "\n".join(report_lines)
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    return target_path


if __name__ == "__main__":
    from src.data_loader import load_cleaned_data
    df = load_cleaned_data()
    generate_empirical_recommendations(df)
