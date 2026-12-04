"""
What-If Scenario Simulation Module for FoodOps AI
Simulates changes in preparation time, order volume, traffic, distance,
kitchen capacity, and delivery partner availability on ETA, workload, and risk.

Clearly distinguishes statistical scenario estimates from proven causal effects.
"""

from typing import Dict, Any
import pandas as pd


def simulate_what_if_scenario(
    risk_engine: Any,
    distance_km: float,
    preparation_time_min: float,
    traffic: str,
    weather: str,
    order_value: float = 550.0,
    number_of_items: int = 3,
    hour: int = 19,
    restaurant_rating: float = 4.2,
    courier_rating: float = 4.4,
    order_volume_per_hr: float = 24.0,
    kitchen_capacity_per_hr: float = 30.0,
    courier_availability_pct: float = 100.0,
) -> Dict[str, Any]:
    """
    Run counterfactual scenario estimation combining the fitted ML Risk Engine
    with operational capacity & rider availability pressure adjustments.
    """
    # Estimate platform baseline ETA consistent with dataset structure
    estimated_eta = round(preparation_time_min * 0.95 + distance_km * 3.1 + 4.0, 1)

    features_df = pd.DataFrame([{
        "distance_km": float(distance_km),
        "preparation_time_min": float(preparation_time_min),
        "hour": int(hour),
        "number_of_items": int(number_of_items),
        "order_value": float(order_value),
        "estimated_delivery_min": float(estimated_eta),
        "restaurant_rating": float(restaurant_rating),
        "courier_rating": float(courier_rating),
        "traffic": str(traffic),
        "weather": str(weather),
    }])

    base_assessment = risk_engine.assess_order(features_df)

    # Operational capacity & courier availability heuristic adjustments (explicitly marked as scenario overlays)
    utilization_pct = (float(order_volume_per_hr) / max(1.0, float(kitchen_capacity_per_hr))) * 100.0
    capacity_penalty_min = max(0.0, (utilization_pct - 80.0) * 0.18)
    courier_penalty_min = max(0.0, (100.0 - float(courier_availability_pct)) * 0.15)
    operational_offset_min = round(capacity_penalty_min + courier_penalty_min, 1)

    adj_pred_min = round(base_assessment["predicted_delivery_min"] + operational_offset_min, 1)
    adj_lower_min = round(max(10.0, base_assessment["conformal_lower_min"] + operational_offset_min), 1)
    adj_upper_min = round(base_assessment["conformal_upper_min"] + operational_offset_min, 1)

    adj_p_delay = risk_engine.calculate_delay_probability(adj_pred_min)
    # Increase dissatisfaction risk proportionally if operational overload adds delay
    extra_dissat = min(0.25, operational_offset_min * 0.018)
    adj_p_dissat = min(0.99, base_assessment["dissatisfaction_probability"] + extra_dissat)

    adj_score = risk_engine.calculate_priority_score(
        adj_p_delay,
        adj_p_dissat,
        adj_pred_min,
        adj_upper_min - adj_lower_min,
    )
    rec = risk_engine.determine_action_recommendation(
        adj_score, adj_p_delay, adj_p_dissat, adj_upper_min - adj_lower_min
    )

    return {
        "ml_baseline_delivery_min": base_assessment["predicted_delivery_min"],
        "operational_load_offset_min": operational_offset_min,
        "scenario_predicted_delivery_min": adj_pred_min,
        "conformal_lower_min": adj_lower_min,
        "conformal_upper_min": adj_upper_min,
        "kitchen_utilization_pct": round(utilization_pct, 1),
        "delay_probability": round(adj_p_delay, 4),
        "dissatisfaction_probability": round(adj_p_dissat, 4),
        "priority_risk_score": round(adj_score, 1),
        "risk_category": rec["risk_category"],
        "recommended_action": rec["recommended_action"],
        "causal_disclaimer": (
            "Scenario outputs represent statistical model sensitivity plus operational capacity heuristics, "
            "not proven causal effects. Validate major policy changes via controlled A/B experiments."
        ),
    }
