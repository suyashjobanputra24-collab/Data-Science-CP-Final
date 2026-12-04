"""
AI Action Recommendation Engine for FoodOps AI
Produces structured, transparent, rule-based operational recommendations with
explicit business controls (never executes destructive actions automatically).
"""

from typing import Dict, Any, List


def generate_structured_recommendations(
    priority_score: float,
    predicted_delivery_min: float,
    preparation_time_min: float,
    p_delay: float,
    p_dissat: float,
    interval_width: float,
    traffic: str,
    weather: str,
    kitchen_utilization_pct: float = 70.0,
    outlet_delay_rate_pct: float = 20.0,
) -> List[Dict[str, Any]]:
    """
    Generate structured manager recommendations containing:
    1. identified_problem
    2. supporting_evidence
    3. suggested_action
    4. expected_impact (explicitly labeled as qualitative when unmeasured)
    5. priority_level (CRITICAL / HIGH / MODERATE / LOW)
    """
    recs: List[Dict[str, Any]] = []

    if preparation_time_min >= 26.5:
        recs.append({
            "code": "PREP_DELAY_RISK",
            "identified_problem": "High Kitchen Preparation Delay Risk",
            "supporting_evidence": (
                f"Preparation time is {preparation_time_min:.1f} min (above upper-quartile threshold of 26.3 min, "
                f"associated with 52.8 min average total delivery duration in historical data)."
            ),
            "suggested_action": "Investigate kitchen ticket backlog and hold courier dispatch until prep reaches 70% completion.",
            "expected_impact": "Qualitative: Reduces courier idle wait time and kitchen bottleneck spillover (unmeasured without live A/B test).",
            "priority_level": "CRITICAL" if preparation_time_min >= 32.0 else "HIGH",
            "requires_human_approval": True,
        })

    if traffic in ("High", "Jam") or weather in ("Rainy", "Stormy"):
        recs.append({
            "code": "TRANSIT_SURGE_RISK",
            "identified_problem": "Adverse Traffic / Weather Transit Delay Risk",
            "supporting_evidence": (
                f"Order encounters {traffic} traffic and {weather} weather; historical Stormy/Jam conditions "
                f"add +13.3 min on average versus Low/Clear baseline (50.7m vs 37.4m)."
            ),
            "suggested_action": "Review customer-facing delivery ETA buffer and prioritize proximate riders for express dispatch.",
            "expected_impact": "Aligns customer expectations to mitigate late-delivery rating penalty (-0.79 stars above 45 min).",
            "priority_level": "HIGH" if (traffic == "Jam" or weather == "Stormy") else "MODERATE",
            "requires_human_approval": True,
        })

    if p_dissat >= 0.35:
        recs.append({
            "code": "DISSATISFACTION_RISK",
            "identified_problem": "Elevated Customer Dissatisfaction Risk",
            "supporting_evidence": (
                f"Calibrated dissatisfaction probability is {p_dissat * 100:.1f}% "
                f"(predicted ETA {predicted_delivery_min:.1f}m vs 40.0m SLA, delay likelihood {p_delay * 100:.1f}%)."
            ),
            "suggested_action": "Consider proactive customer status communication with transparent kitchen & courier milestones.",
            "expected_impact": "Qualitative: Proactive transparency reduces uncertainty-driven negative reviews; requires ops confirmation.",
            "priority_level": "CRITICAL" if p_dissat >= 0.60 else "HIGH",
            "requires_human_approval": True,
        })

    if kitchen_utilization_pct >= 85.0:
        recs.append({
            "code": "KITCHEN_CAPACITY_OVERLOAD",
            "identified_problem": "High Kitchen Workload & Capacity Pressure",
            "supporting_evidence": (
                f"Outlet kitchen capacity utilization is {kitchen_utilization_pct:.1f}% (above 85% overload threshold)."
            ),
            "suggested_action": "Review incoming order throttling or temporarily extend prep-time promise on POS/aggregator channels.",
            "expected_impact": "Qualitative: Prevents cascading queue delays across concurrent tickets.",
            "priority_level": "CRITICAL" if kitchen_utilization_pct >= 95.0 else "HIGH",
            "requires_human_approval": True,
        })

    if outlet_delay_rate_pct >= 45.0:
        recs.append({
            "code": "OUTLET_BOTTLENECK",
            "identified_problem": "Repeated Outlet SLA Delays",
            "supporting_evidence": (
                f"Outlet rolling SLA breach rate is {outlet_delay_rate_pct:.1f}% across recent orders."
            ),
            "suggested_action": "Investigate outlet prep station staffing, packaging bottlenecks, and courier handoff delays.",
            "expected_impact": "Empirical target: Bringing median delivery below 35–40 min restores higher rating tier (>4.5 stars).",
            "priority_level": "HIGH",
            "requires_human_approval": True,
        })

    if interval_width >= 16.0:
        recs.append({
            "code": "HIGH_FORECAST_UNCERTAINTY",
            "identified_problem": "Elevated Conformal Prediction Uncertainty",
            "supporting_evidence": (
                f"90% Conformal interval width is {interval_width:.1f} min, indicating elevated delivery variance."
            ),
            "suggested_action": "Flag dispatch for manual supervisor monitoring before promising narrow arrival windows.",
            "expected_impact": "Reduces unexpected SLA surprises under volatile road/weather conditions.",
            "priority_level": "MODERATE",
            "requires_human_approval": True,
        })

    if not recs:
        recs.append({
            "code": "NOMINAL_OPERATION",
            "identified_problem": "No Immediate Operational Risk Detected",
            "supporting_evidence": (
                f"Priority score is {priority_score:.1f}/100 with predicted delivery {predicted_delivery_min:.1f} min "
                f"and {p_dissat * 100:.1f}% dissatisfaction risk."
            ),
            "suggested_action": "Proceed with standard automated dispatch workflow.",
            "expected_impact": "Maintains normal SLA adherence.",
            "priority_level": "LOW",
            "requires_human_approval": False,
        })

    rank_order = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2, "LOW": 3}
    recs.sort(key=lambda r: rank_order.get(r["priority_level"], 4))
    return recs
