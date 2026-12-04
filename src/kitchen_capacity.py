"""
Kitchen Capacity Intelligence Module for FoodOps AI
Estimates current kitchen workload, expected incoming hourly orders,
capacity utilization %, preparation bottlenecks, and overload warnings.
"""

from typing import Dict, Any, List


def evaluate_kitchen_capacity(
    outlet_name: str,
    outlet_code: str,
    active_orders_count: int,
    predicted_incoming_next_hr: float,
    hourly_capacity: int,
    avg_prep_time_min: float,
    p90_prep_time_min: float,
    delayed_orders_pct: float,
) -> Dict[str, Any]:
    """
    Compute operational kitchen capacity metrics and manager alerts.
    """
    safe_cap = max(1, int(hourly_capacity))
    # Effective workload combines active tickets + expected incoming hour demand
    projected_load = max(active_orders_count, predicted_incoming_next_hr)
    utilization_pct = min(140.0, (projected_load / safe_cap) * 100.0)
    current_util_pct = min(140.0, (active_orders_count / safe_cap) * 100.0)

    bottlenecks: List[str] = []
    if avg_prep_time_min > 25.0:
        bottlenecks.append(f"Elevated mean prep duration ({avg_prep_time_min:.1f} min > 25 min target)")
    if p90_prep_time_min > 32.0:
        bottlenecks.append(f"Tail kitchen backlog (P90 prep time {p90_prep_time_min:.1f} min)")
    if delayed_orders_pct > 35.0:
        bottlenecks.append(f"Downstream SLA spillover ({delayed_orders_pct:.1f}% orders > 40m)")

    if utilization_pct >= 95.0 or (utilization_pct >= 85.0 and avg_prep_time_min >= 25.0):
        overload_risk = "CRITICAL"
        alert_message = (
            f"Overload Warning: {outlet_name} projected at {utilization_pct:.0f}% capacity "
            f"({projected_load:.0f}/{safe_cap} orders/hr). Review incoming order throttling and prep station staffing."
        )
    elif utilization_pct >= 75.0 or len(bottlenecks) >= 2:
        overload_risk = "HIGH"
        alert_message = (
            f"High Utilization Alert: {outlet_name} at {utilization_pct:.0f}% projected load. "
            "Monitor kitchen queue closely before peak surge."
        )
    elif utilization_pct >= 55.0:
        overload_risk = "MODERATE"
        alert_message = f"Balanced Load: {outlet_name} operating at {utilization_pct:.0f}% capacity."
    else:
        overload_risk = "LOW"
        alert_message = f"Optimal Headroom: {outlet_name} has ample kitchen capacity ({utilization_pct:.0f}% utilized)."

    return {
        "outlet_code": outlet_code,
        "outlet_name": outlet_name,
        "hourly_capacity": safe_cap,
        "active_orders_count": int(active_orders_count),
        "predicted_incoming_next_hr": round(float(predicted_incoming_next_hr), 1),
        "current_utilization_pct": round(float(current_util_pct), 1),
        "projected_utilization_pct": round(float(utilization_pct), 1),
        "avg_prep_time_min": round(float(avg_prep_time_min), 1),
        "p90_prep_time_min": round(float(p90_prep_time_min), 1),
        "overload_risk": overload_risk,
        "bottlenecks": bottlenecks,
        "alert_message": alert_message,
    }
