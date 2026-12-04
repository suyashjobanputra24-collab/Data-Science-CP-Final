"""
Customer Retention Intelligence Module for FoodOps AI
Computes descriptive customer-level indicators (repeat dissatisfaction, frequent
delayed deliveries, rating trajectory, and rule-based churn risk flags).

METHODOLOGICAL DISCLOSURE:
Because the canonical dataset does not contain native longitudinal customer IDs,
customer cohorts are derived from an explicit deterministic customer-ID overlay
for SaaS demonstration. Indicators are strictly descriptive and labeled as such—not
represented as longitudinal survival/churn predictions.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd


def compute_customer_retention_analytics(orders_df: pd.DataFrame, max_profiles: int = 100) -> Dict[str, Any]:
    """
    Aggregate customer-level experience indicators from order records containing `customer_id`.
    """
    if orders_df.empty or "customer_id" not in orders_df.columns:
        return {
            "disclosure": "Descriptive indicators only (insufficient longitudinal customer history for predictive churn modeling).",
            "summary": {"total_customers": 0, "high_risk_customers": 0, "repeat_dissat_customers": 0, "frequent_delay_customers": 0},
            "profiles": [],
        }

    df = orders_df.copy()
    df["is_delayed"] = df["actual_delivery_min"] > 40.0
    df["is_dissatisfied"] = df["satisfaction"] == "Not Satisfied"

    grouped = df.groupby("customer_id").agg(
        total_orders=("order_id", "count"),
        delayed_orders=("is_delayed", "sum"),
        dissatisfied_orders=("is_dissatisfied", "sum"),
        rated_orders=("customer_rating", "count"),
        avg_rating=("customer_rating", "mean"),
        avg_delivery_min=("actual_delivery_min", "mean"),
        total_spend=("order_value", "sum"),
    ).reset_index()

    grouped["delay_rate_pct"] = np.round((grouped["delayed_orders"] / grouped["total_orders"]) * 100.0, 1)
    grouped["dissat_rate_pct"] = np.where(
        grouped["rated_orders"] > 0,
        np.round((grouped["dissatisfied_orders"] / grouped["rated_orders"]) * 100.0, 1),
        0.0,
    )

    def _classify_indicator(row: pd.Series) -> str:
        # Descriptive rule-based churn risk indicator
        if row["dissatisfied_orders"] >= 2 or (row["delay_rate_pct"] >= 60.0 and row["total_orders"] >= 3):
            return "HIGH"
        if row["dissatisfied_orders"] == 1 or row["delay_rate_pct"] >= 40.0:
            return "MODERATE"
        return "LOW"

    grouped["churn_risk_indicator"] = grouped.apply(_classify_indicator, axis=1)

    # Sort highest risk + highest spend first
    risk_rank = {"HIGH": 0, "MODERATE": 1, "LOW": 2}
    grouped["_rank"] = grouped["churn_risk_indicator"].map(risk_rank)
    grouped = grouped.sort_values(["_rank", "dissatisfied_orders", "delayed_orders", "total_spend"], ascending=[True, False, False, False])

    high_risk_cnt = int((grouped["churn_risk_indicator"] == "HIGH").sum())
    mod_risk_cnt = int((grouped["churn_risk_indicator"] == "MODERATE").sum())
    repeat_dissat_cnt = int((grouped["dissatisfied_orders"] >= 2).sum())
    freq_delay_cnt = int((grouped["delay_rate_pct"] >= 50.0).sum())

    profiles: List[Dict[str, Any]] = []
    for r in grouped.head(max_profiles).itertuples():
        profiles.append({
            "customer_id": r.customer_id,
            "total_orders": int(r.total_orders),
            "delayed_orders": int(r.delayed_orders),
            "delay_rate_pct": float(r.delay_rate_pct),
            "dissatisfied_orders": int(r.dissatisfied_orders),
            "dissat_rate_pct": float(r.dissat_rate_pct),
            "avg_rating": round(float(r.avg_rating), 2) if pd.notna(r.avg_rating) else None,
            "avg_delivery_min": round(float(r.avg_delivery_min), 1),
            "total_spend": round(float(r.total_spend), 2),
            "churn_risk_indicator": r.churn_risk_indicator,
            "indicator_type": "Descriptive Indicator (Rule-Based)",
        })

    return {
        "disclosure": (
            "Descriptive customer-experience indicators computed over simulated customer IDs mapped onto the "
            "canonical dataset. Not a longitudinal predictive churn model."
        ),
        "summary": {
            "total_customers": int(len(grouped)),
            "high_risk_customers": high_risk_cnt,
            "moderate_risk_customers": mod_risk_cnt,
            "repeat_dissat_customers": repeat_dissat_cnt,
            "frequent_delay_customers": freq_delay_cnt,
        },
        "profiles": profiles,
    }
