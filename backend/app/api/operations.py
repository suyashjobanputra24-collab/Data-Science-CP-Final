"""
Operations API Routes:
- Executive Overview KPIs & Trends
- Live Operations Feed & Anomaly Stream
- Searchable/Filterable Order Intelligence + Order Detail with SHAP Explanations
- Risk & Interventions Queue + Intervention Workflow Updates
"""

import json
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
import pandas as pd
from pydantic import BaseModel
from sqlalchemy import func, case, or_
from sqlalchemy.orm import Session

from backend.app.core.deps import get_current_user, require_roles, record_audit_event
from backend.app.db.session import get_db
from backend.app.db.models import Order, Outlet, InterventionLog, User
from backend.app.services.ml_service import ml_service
from src.action_engine import generate_structured_recommendations
from src.config import NUMERICAL_FEATURES, CATEGORICAL_FEATURES

router = APIRouter(tags=["Operations & Risk Intelligence"])


class InterventionUpdateRequest(BaseModel):
    new_status: str  # OPEN | ACKNOWLEDGED | IN_PROGRESS | RESOLVED | DISMISSED
    action_taken: str
    notes: Optional[str] = ""


def _order_to_dict(o: Order, outlet_name: Optional[str] = None) -> dict:
    return {
        "id": o.id,
        "order_id": o.order_id,
        "outlet_id": o.outlet_id,
        "outlet_name": outlet_name or "Unassigned",
        "customer_id": o.customer_id,
        "courier_id": o.courier_id,
        "zone_name": o.zone_name,
        "order_status": o.order_status,
        "order_date": o.order_date,
        "distance_km": o.distance_km,
        "preparation_time_min": o.preparation_time_min,
        "traffic": o.traffic,
        "weather": o.weather,
        "hour": o.hour,
        "number_of_items": o.number_of_items,
        "order_value": o.order_value,
        "restaurant_rating": o.restaurant_rating,
        "courier_rating": o.courier_rating,
        "estimated_delivery_min": o.estimated_delivery_min,
        "actual_delivery_min": o.actual_delivery_min,
        "customer_rating": o.customer_rating,
        "satisfaction": o.satisfaction,
        "predicted_prep_min": o.predicted_prep_min,
        "predicted_delivery_min": o.predicted_delivery_min,
        "conformal_lower_min": o.conformal_lower_min,
        "conformal_upper_min": o.conformal_upper_min,
        "delay_probability": o.delay_probability,
        "dissatisfaction_probability": o.dissatisfaction_probability,
        "priority_risk_score": o.priority_risk_score,
        "risk_category": o.risk_category,
        "recommended_action": o.recommended_action,
        "is_anomaly": o.is_anomaly,
        "anomaly_score": o.anomaly_score,
        "anomaly_reason": o.anomaly_reason,
        "intervention_status": o.intervention_status,
        "data_source": o.data_source,
    }


@router.get("/overview")
def get_executive_overview(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return strictly tenant-scoped KPIs, performance trends, high-priority alerts, and outlet comparison."""
    org_id = current_user.organization_id
    ml_service.initialize()

    total_orders = db.query(func.count(Order.id)).filter(Order.organization_id == org_id).scalar() or 0
    avg_delivery = db.query(func.avg(Order.actual_delivery_min)).filter(Order.organization_id == org_id).scalar() or 0.0
    avg_prep = db.query(func.avg(Order.preparation_time_min)).filter(Order.organization_id == org_id).scalar() or 0.0
    predicted_delays = db.query(func.count(Order.id)).filter(
        Order.organization_id == org_id, Order.predicted_delivery_min > 40.0
    ).scalar() or 0
    high_dissat_risk = db.query(func.count(Order.id)).filter(
        Order.organization_id == org_id, Order.dissatisfaction_probability >= 0.35
    ).scalar() or 0
    critical_count = db.query(func.count(Order.id)).filter(
        Order.organization_id == org_id, Order.priority_risk_score >= 70.0
    ).scalar() or 0
    anomaly_count = db.query(func.count(Order.id)).filter(
        Order.organization_id == org_id, Order.is_anomaly == True
    ).scalar() or 0
    cancelled_count = db.query(func.count(Order.id)).filter(
        Order.organization_id == org_id, Order.order_status == "CANCELLED"
    ).scalar() or 0

    # Kitchen capacity utilization across outlets (peak-hour proxy)
    outlets = db.query(Outlet).filter(Outlet.organization_id == org_id).all()
    total_hourly_cap = sum(o.hourly_capacity for o in outlets) or 30
    peak_hr_orders = db.query(func.count(Order.id)).filter(
        Order.organization_id == org_id, Order.hour == 20
    ).scalar() or 0
    avg_peak_hr_load = peak_hr_orders / 30.0  # across 30-day overlay
    avg_utilization_pct = round(min(100.0, (avg_peak_hr_load / total_hourly_cap) * 100.0), 1)

    # Hourly performance trend
    hourly_rows = (
        db.query(
            Order.hour,
            func.count(Order.id).label("orders"),
            func.avg(Order.actual_delivery_min).label("avg_delivery"),
            func.avg(Order.preparation_time_min).label("avg_prep"),
            func.avg(Order.priority_risk_score).label("avg_risk"),
        )
        .filter(Order.organization_id == org_id)
        .group_by(Order.hour)
        .order_by(Order.hour)
        .all()
    )
    hourly_trend = [
        {
            "hour": f"{r.hour:02d}:00",
            "orders": int(r.orders),
            "avg_delivery_min": round(float(r.avg_delivery or 0), 1),
            "avg_prep_min": round(float(r.avg_prep or 0), 1),
            "avg_risk_score": round(float(r.avg_risk or 0), 1),
        }
        for r in hourly_rows
    ]

    # Outlet performance summary
    outlet_rows = (
        db.query(
            Outlet.id,
            Outlet.code,
            Outlet.name,
            Outlet.zone_name,
            Outlet.city,
            Outlet.hourly_capacity,
            func.count(Order.id).label("total_orders"),
            func.avg(Order.actual_delivery_min).label("avg_delivery"),
            func.avg(Order.preparation_time_min).label("avg_prep"),
            func.avg(Order.customer_rating).label("avg_rating"),
            func.sum(case((Order.actual_delivery_min > 40.0, 1), else_=0)).label("sla_breaches"),
            func.sum(case((Order.priority_risk_score >= 70.0, 1), else_=0)).label("critical_orders"),
        )
        .outerjoin(Order, Order.outlet_id == Outlet.id)
        .filter(Outlet.organization_id == org_id)
        .group_by(Outlet.id)
        .all()
    )
    outlet_perf = []
    for o in outlet_rows:
        tot = int(o.total_orders or 0)
        breaches = int(o.sla_breaches or 0)
        outlet_perf.append({
            "outlet_id": o.id,
            "code": o.code,
            "name": o.name,
            "zone_name": o.zone_name,
            "city": o.city,
            "hourly_capacity": o.hourly_capacity,
            "total_orders": tot,
            "avg_delivery_min": round(float(o.avg_delivery or 0), 1),
            "avg_prep_min": round(float(o.avg_prep or 0), 1),
            "avg_rating": round(float(o.avg_rating or 0), 2) if o.avg_rating else None,
            "sla_breach_pct": round((breaches / max(1, tot)) * 100.0, 1),
            "critical_orders": int(o.critical_orders or 0),
        })

    # Top 6 High-Priority Alerts
    alert_rows = (
        db.query(Order, Outlet.name)
        .outerjoin(Outlet, Order.outlet_id == Outlet.id)
        .filter(Order.organization_id == org_id, Order.priority_risk_score >= 70.0)
        .order_by(Order.priority_risk_score.desc())
        .limit(6)
        .all()
    )
    alerts = [
        {
            "order_id": o.order_id,
            "outlet_name": oname or "Unassigned",
            "priority_risk_score": o.priority_risk_score,
            "risk_category": o.risk_category,
            "predicted_delivery_min": o.predicted_delivery_min,
            "traffic": o.traffic,
            "weather": o.weather,
            "recommended_action": o.recommended_action,
            "intervention_status": o.intervention_status,
        }
        for o, oname in alert_rows
    ]

    return {
        "data_disclosure": "Tenant metrics computed from canonical 5,500-record prototype dataset + deterministic operational overlays.",
        "kpis": {
            "total_orders": total_orders,
            "avg_delivery_min": round(float(avg_delivery), 1),
            "avg_prep_min": round(float(avg_prep), 1),
            "predicted_delays_count": predicted_delays,
            "predicted_delays_pct": round((predicted_delays / max(1, total_orders)) * 100.0, 1),
            "dissatisfaction_risk_count": high_dissat_risk,
            "dissatisfaction_risk_pct": round((high_dissat_risk / max(1, total_orders)) * 100.0, 1),
            "critical_risk_count": critical_count,
            "anomaly_count": anomaly_count,
            "kitchen_capacity_utilization_pct": avg_utilization_pct,
            "cancellation_rate_pct": round((cancelled_count / max(1, total_orders)) * 100.0, 2) if cancelled_count else 0.0,
            "cancellation_note": "No cancellations in canonical dataset (0.0%)",
        },
        "hourly_trend": hourly_trend,
        "outlet_performance": outlet_perf,
        "high_priority_alerts": alerts,
        "model_health": {
            "conformal_coverage_pct": round(ml_service.benchmark_summary["conformal_eval"]["empirical_coverage"] * 100.0, 2),
            "conformal_margin_min": ml_service.benchmark_summary["conformal_eval"]["conformal_margin_q_min"],
            "queue_pr_auc": ml_service.benchmark_summary["queue_eval"]["ranking_metrics"]["pr_auc_failure"],
        },
    }


@router.get("/orders")
def list_orders(
    search: str = Query(default=""),
    risk_category: str = Query(default="ALL"),
    status_filter: str = Query(default="ALL"),
    outlet_id: Optional[int] = Query(default=None),
    anomalies_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=250),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Searchable, filterable, paginated tenant-scoped Order Intelligence feed."""
    q = (
        db.query(Order, Outlet.name)
        .outerjoin(Outlet, Order.outlet_id == Outlet.id)
        .filter(Order.organization_id == current_user.organization_id)
    )

    if search.strip():
        s = f"%{search.strip()}%"
        q = q.filter(
            or_(
                Order.order_id.ilike(s),
                Order.zone_name.ilike(s),
                Order.traffic.ilike(s),
                Order.weather.ilike(s),
                Outlet.name.ilike(s),
            )
        )

    if risk_category != "ALL":
        if risk_category == "CRITICAL":
            q = q.filter(Order.priority_risk_score >= 70.0)
        elif risk_category == "HIGH":
            q = q.filter(Order.priority_risk_score >= 50.0, Order.priority_risk_score < 70.0)
        elif risk_category == "MODERATE":
            q = q.filter(Order.priority_risk_score >= 30.0, Order.priority_risk_score < 50.0)
        elif risk_category == "LOW":
            q = q.filter(Order.priority_risk_score < 30.0)

    if status_filter != "ALL":
        q = q.filter(Order.order_status == status_filter)

    if outlet_id is not None:
        q = q.filter(Order.outlet_id == outlet_id)

    if anomalies_only:
        q = q.filter(Order.is_anomaly == True)

    total = q.count()
    items = (
        q.order_by(Order.priority_risk_score.desc(), Order.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "orders": [_order_to_dict(o, oname) for o, oname in items],
    }


@router.get("/orders/{order_id}")
def get_order_detail(
    order_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Fetch full Order Intelligence profile including local SHAP explanation & intervention history."""
    row = (
        db.query(Order, Outlet.name)
        .outerjoin(Outlet, Order.outlet_id == Outlet.id)
        .filter(Order.organization_id == current_user.organization_id, Order.order_id == order_id)
        .first()
    )
    if not row:
        raise HTTPException(status_code=404, detail="Order not found in your organization.")

    o, outlet_name = row
    ml_service.initialize()

    feat_df = pd.DataFrame([{
        "distance_km": o.distance_km,
        "preparation_time_min": o.preparation_time_min,
        "hour": o.hour,
        "number_of_items": o.number_of_items,
        "order_value": o.order_value,
        "estimated_delivery_min": o.estimated_delivery_min,
        "restaurant_rating": o.restaurant_rating,
        "courier_rating": o.courier_rating,
        "traffic": o.traffic,
        "weather": o.weather,
    }])

    shap_exp = ml_service.explainer.explain_order(feat_df)
    structured_recs = generate_structured_recommendations(
        priority_score=o.priority_risk_score or 0.0,
        predicted_delivery_min=o.predicted_delivery_min or 40.0,
        preparation_time_min=o.preparation_time_min,
        p_delay=o.delay_probability or 0.0,
        p_dissat=o.dissatisfaction_probability or 0.0,
        interval_width=(o.conformal_upper_min or 45.0) - (o.conformal_lower_min or 35.0),
        traffic=o.traffic,
        weather=o.weather,
    )

    logs = (
        db.query(InterventionLog)
        .filter(InterventionLog.organization_id == current_user.organization_id, InterventionLog.order_db_id == o.id)
        .order_by(InterventionLog.created_at.desc())
        .all()
    )

    return {
        "order": _order_to_dict(o, outlet_name),
        "shap_explanation": shap_exp,
        "structured_recommendations": structured_recs,
        "intervention_history": [
            {
                "id": l.id,
                "actor_email": l.actor_email,
                "previous_status": l.previous_status,
                "new_status": l.new_status,
                "action_taken": l.action_taken,
                "notes": l.notes,
                "created_at": l.created_at.isoformat(),
            }
            for l in logs
        ],
    }


@router.post("/orders/{order_id}/intervene")
def update_order_intervention(
    order_id: str,
    payload: InterventionUpdateRequest,
    current_user: User = Depends(require_roles(["org_admin", "ops_manager", "kitchen_manager"])),
    db: Session = Depends(get_db),
):
    """Log an operator intervention action (RBAC-protected, never auto-executes cancellations/refunds)."""
    allowed = {"OPEN", "ACKNOWLEDGED", "IN_PROGRESS", "RESOLVED", "DISMISSED"}
    if payload.new_status not in allowed:
        raise HTTPException(status_code=400, detail=f"Invalid status. Allowed: {', '.join(allowed)}")

    order_obj = db.query(Order).filter(
        Order.organization_id == current_user.organization_id,
        Order.order_id == order_id,
    ).first()
    if not order_obj:
        raise HTTPException(status_code=404, detail="Order not found in your organization.")

    prev_status = order_obj.intervention_status
    order_obj.intervention_status = payload.new_status

    log_entry = InterventionLog(
        organization_id=current_user.organization_id,
        order_db_id=order_obj.id,
        actor_email=current_user.email,
        previous_status=prev_status,
        new_status=payload.new_status,
        action_taken=payload.action_taken,
        notes=payload.notes or "",
    )
    db.add(log_entry)
    db.commit()

    record_audit_event(
        db,
        current_user,
        "INTERVENTION_UPDATE",
        f"order/{order_id}",
        json.dumps({"from": prev_status, "to": payload.new_status, "action": payload.action_taken}),
    )

    return {"status": "updated", "order_id": order_id, "intervention_status": payload.new_status}


@router.get("/live-operations")
def get_live_operations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return active Preparing/In-Transit orders and Isolation Forest anomaly stream."""
    org_id = current_user.organization_id
    active_rows = (
        db.query(Order, Outlet.name)
        .outerjoin(Outlet, Order.outlet_id == Outlet.id)
        .filter(
            Order.organization_id == org_id,
            Order.order_status.in_(["PREPARING", "IN_TRANSIT"]),
        )
        .order_by(Order.priority_risk_score.desc())
        .limit(60)
        .all()
    )

    # Fallback if tenant only has historical orders
    if not active_rows:
        active_rows = (
            db.query(Order, Outlet.name)
            .outerjoin(Outlet, Order.outlet_id == Outlet.id)
            .filter(Order.organization_id == org_id)
            .order_by(Order.id.desc())
            .limit(40)
            .all()
        )

    anomaly_rows = (
        db.query(Order, Outlet.name)
        .outerjoin(Outlet, Order.outlet_id == Outlet.id)
        .filter(Order.organization_id == org_id, Order.is_anomaly == True)
        .order_by(Order.anomaly_score.desc())
        .limit(20)
        .all()
    )

    return {
        "active_orders": [_order_to_dict(o, oname) for o, oname in active_rows],
        "anomalies": [_order_to_dict(o, oname) for o, oname in anomaly_rows],
    }


@router.get("/risk-queue")
def get_risk_queue_and_metrics(
    risk_filter: str = Query(default="ALL"),
    limit: int = Query(default=60, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return prioritized risk queue, intervention logs, and scientific ranking/calibration metrics."""
    org_id = current_user.organization_id
    ml_service.initialize()

    q = (
        db.query(Order, Outlet.name)
        .outerjoin(Outlet, Order.outlet_id == Outlet.id)
        .filter(Order.organization_id == org_id)
    )
    if risk_filter == "CRITICAL":
        q = q.filter(Order.priority_risk_score >= 70.0)
    elif risk_filter == "HIGH":
        q = q.filter(Order.priority_risk_score >= 50.0, Order.priority_risk_score < 70.0)
    elif risk_filter == "MODERATE":
        q = q.filter(Order.priority_risk_score >= 30.0, Order.priority_risk_score < 50.0)
    elif risk_filter == "LOW":
        q = q.filter(Order.priority_risk_score < 30.0)

    queue_items = q.order_by(Order.priority_risk_score.desc()).limit(limit).all()

    recent_logs = (
        db.query(InterventionLog, Order.order_id)
        .join(Order, InterventionLog.order_db_id == Order.id)
        .filter(InterventionLog.organization_id == org_id)
        .order_by(InterventionLog.created_at.desc())
        .limit(25)
        .all()
    )

    return {
        "queue": [_order_to_dict(o, oname) for o, oname in queue_items],
        "ranking_evaluation": ml_service.benchmark_summary["queue_eval"],
        "conformal_evaluation": ml_service.benchmark_summary["conformal_eval"],
        "resolution_history": [
            {
                "id": log.id,
                "order_id": oid,
                "actor_email": log.actor_email,
                "previous_status": log.previous_status,
                "new_status": log.new_status,
                "action_taken": log.action_taken,
                "notes": log.notes,
                "created_at": log.created_at.isoformat(),
            }
            for log, oid in recent_logs
        ],
    }
