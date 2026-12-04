"""
AI & Domain Intelligence API Routes:
- AI Predictions (Single Inference + Prep Time + SHAP + Benchmarks)
- What-If Scenario Simulator
- Demand Forecasting (Chronological hourly/daily/outlet)
- Kitchen Capacity Intelligence
- Delivery Network & Geographic Zone Analytics
- Customer Retention Intelligence
- Outlet Performance & CRUD
"""

import json
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy import func, case
from sqlalchemy.orm import Session

from backend.app.core.deps import get_current_user, require_roles, record_audit_event
from backend.app.db.session import get_db
from backend.app.db.models import Order, Outlet, Brand, User
from backend.app.services.ml_service import ml_service
from src.config import MODEL_OUTPUTS_JSON_PATH
from src.kitchen_capacity import evaluate_kitchen_capacity
from src.retention_intelligence import compute_customer_retention_analytics

router = APIRouter(tags=["AI & Operational Intelligence"])


class PredictionRequest(BaseModel):
    distance_km: float = Field(5.4, ge=0.1, le=50.0)
    preparation_time_min: Optional[float] = Field(None, ge=1.0, le=120.0)
    traffic: str = "High"
    weather: str = "Clear"
    hour: int = Field(20, ge=0, le=23)
    number_of_items: int = Field(3, ge=1, le=30)
    order_value: float = Field(550.0, ge=50.0, le=15000.0)
    restaurant_rating: float = Field(4.2, ge=1.0, le=5.0)
    courier_rating: float = Field(4.4, ge=1.0, le=5.0)
    estimated_delivery_min: Optional[float] = None


class WhatIfRequest(BaseModel):
    distance_km: float = Field(5.4, ge=0.5, le=25.0)
    preparation_time_min: float = Field(22.0, ge=5.0, le=60.0)
    traffic: str = "High"
    weather: str = "Clear"
    order_value: float = Field(550.0, ge=100.0, le=5000.0)
    number_of_items: int = Field(3, ge=1, le=15)
    hour: int = Field(20, ge=0, le=23)
    restaurant_rating: float = Field(4.2, ge=3.0, le=5.0)
    courier_rating: float = Field(4.4, ge=3.0, le=5.0)
    order_volume_per_hr: float = Field(24.0, ge=1.0, le=120.0)
    kitchen_capacity_per_hr: float = Field(30.0, ge=5.0, le=120.0)
    courier_availability_pct: float = Field(100.0, ge=20.0, le=120.0)


class OutletCreateRequest(BaseModel):
    code: str
    name: str
    city: str
    zone_name: str
    latitude: float = 12.9716
    longitude: float = 77.5946
    hourly_capacity: int = Field(30, ge=5, le=300)
    sla_target_min: float = Field(40.0, ge=15.0, le=90.0)


@router.get("/predictions/benchmarks")
def get_model_benchmarks(current_user: User = Depends(get_current_user)):
    """Return regression, classification, prep-time, conformal, anomaly, and global SHAP benchmarks."""
    ml_service.initialize()
    benchmark_file_data = {}
    if MODEL_OUTPUTS_JSON_PATH.exists():
        with open(MODEL_OUTPUTS_JSON_PATH, "r", encoding="utf-8") as f:
            benchmark_file_data = json.load(f)

    return {
        "regression_comparison": benchmark_file_data.get("regression_comparison", []),
        "classification_comparison": benchmark_file_data.get("classification_comparison", []),
        "ablation_study": benchmark_file_data.get("ablation_study", []),
        "segment_traffic": benchmark_file_data.get("segment_traffic", []),
        "segment_weather": benchmark_file_data.get("segment_weather", []),
        "prep_time_benchmarks": ml_service.benchmark_summary["prep_time_benchmarks"],
        "prep_time_best_model": ml_service.benchmark_summary["prep_time_best_model"],
        "prep_time_note": ml_service.benchmark_summary["prep_time_note"],
        "conformal_eval": ml_service.benchmark_summary["conformal_eval"],
        "queue_eval": ml_service.benchmark_summary["queue_eval"],
        "global_shap": ml_service.benchmark_summary["global_shap"],
        "anomaly_summary": ml_service.benchmark_summary["anomaly_summary"],
    }


@router.post("/predictions/predict")
def predict_single_order(
    payload: PredictionRequest,
    current_user: User = Depends(get_current_user),
):
    """Run live ML prediction + prep time forecast + conformal bounds + local SHAP + action recommendations."""
    return ml_service.predict_single_with_explanation(payload.model_dump())


@router.post("/simulator/what-if")
def run_what_if_simulation(
    payload: WhatIfRequest,
    current_user: User = Depends(get_current_user),
):
    """Run interactive what-if counterfactual simulation."""
    return ml_service.run_what_if(payload.model_dump())


@router.get("/forecasting")
def get_demand_forecasting(current_user: User = Depends(get_current_user)):
    """Return chronological hourly/daily/outlet demand forecasts and validation error metrics."""
    ml_service.initialize()
    return ml_service.demand_forecast_bundle


@router.get("/kitchen-intelligence")
def get_kitchen_intelligence(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return outlet-level kitchen capacity utilization, prep trends, bottlenecks, and overload alerts."""
    org_id = current_user.organization_id
    ml_service.initialize()

    outlets = db.query(Outlet).filter(Outlet.organization_id == org_id).all()
    outlet_cards = []
    for o in outlets:
        orders = db.query(Order).filter(Order.organization_id == org_id, Order.outlet_id == o.id).all()
        if not orders:
            continue
        preps = [x.preparation_time_min for x in orders]
        active_cnt = sum(1 for x in orders if x.order_status in ("PREPARING", "IN_TRANSIT"))
        # Peak-hour average + active burst proxy
        peak_cnt = sum(1 for x in orders if x.hour in (19, 20, 21))
        expected_next_hr = max(float(active_cnt), (peak_cnt / 90.0) * 1.35)
        delayed_pct = (sum(1 for x in orders if (x.actual_delivery_min or 0) > o.sla_target_min) / len(orders)) * 100.0

        card = evaluate_kitchen_capacity(
            outlet_name=o.name,
            outlet_code=o.code,
            active_orders_count=active_cnt,
            predicted_incoming_next_hr=expected_next_hr,
            hourly_capacity=o.hourly_capacity,
            avg_prep_time_min=float(np.mean(preps)),
            p90_prep_time_min=float(np.percentile(preps, 90)),
            delayed_orders_pct=delayed_pct,
        )
        card["outlet_id"] = o.id
        card["total_orders"] = len(orders)
        outlet_cards.append(card)

    # Prep time trend by hour of day
    prep_by_hour = (
        db.query(
            Order.hour,
            func.avg(Order.preparation_time_min).label("avg_prep"),
            func.avg(Order.predicted_prep_min).label("pred_prep"),
            func.count(Order.id).label("volume"),
        )
        .filter(Order.organization_id == org_id)
        .group_by(Order.hour)
        .order_by(Order.hour)
        .all()
    )
    prep_trends = [
        {
            "hour": f"{r.hour:02d}:00",
            "avg_prep_min": round(float(r.avg_prep or 0), 1),
            "predicted_prep_min": round(float(r.pred_prep or 0), 1),
            "order_volume": int(r.volume),
        }
        for r in prep_by_hour
    ]

    return {
        "outlets": outlet_cards,
        "prep_trends": prep_trends,
        "prep_model_summary": {
            "best_model": ml_service.benchmark_summary["prep_time_best_model"],
            "benchmarks": ml_service.benchmark_summary["prep_time_benchmarks"],
            "note": ml_service.benchmark_summary["prep_time_note"],
        },
        "anomaly_summary": ml_service.benchmark_summary["anomaly_summary"],
    }


@router.get("/delivery-network")
def get_delivery_network(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return zone-level delivery intelligence, geographic overlay points, traffic impact, and courier analytics."""
    org_id = current_user.organization_id

    outlets = db.query(Outlet).filter(Outlet.organization_id == org_id).all()
    orders = db.query(Order).filter(Order.organization_id == org_id).all()
    if not orders:
        return {"disclosure": "No orders for tenant.", "zones": [], "traffic_impact": [], "couriers": [], "map_points": []}

    df = pd.DataFrame([
        {
            "order_id": o.order_id,
            "zone_name": o.zone_name or "Unknown",
            "distance_km": o.distance_km,
            "actual_delivery_min": o.actual_delivery_min or 0.0,
            "predicted_delivery_min": o.predicted_delivery_min or 0.0,
            "priority_risk_score": o.priority_risk_score or 0.0,
            "traffic": o.traffic,
            "weather": o.weather,
            "courier_id": o.courier_id,
            "courier_rating": o.courier_rating,
            "dest_lat": o.dest_lat,
            "dest_lng": o.dest_lng,
        }
        for o in orders
    ])
    df["is_delayed"] = df["actual_delivery_min"] > 40.0

    # Zone comparison
    zones = []
    for z, grp in df.groupby("zone_name"):
        zones.append({
            "zone_name": z,
            "order_count": int(len(grp)),
            "avg_delivery_min": round(float(grp["actual_delivery_min"].mean()), 1),
            "avg_distance_km": round(float(grp["distance_km"].mean()), 2),
            "delay_rate_pct": round(float(grp["is_delayed"].mean() * 100.0), 1),
            "avg_risk_score": round(float(grp["priority_risk_score"].mean()), 1),
        })
    zones.sort(key=lambda r: r["delay_rate_pct"], reverse=True)

    # Traffic impact
    traffic_impact = []
    for tr, grp in df.groupby("traffic"):
        traffic_impact.append({
            "traffic": tr,
            "order_count": int(len(grp)),
            "avg_delivery_min": round(float(grp["actual_delivery_min"].mean()), 1),
            "delay_rate_pct": round(float(grp["is_delayed"].mean() * 100.0), 1),
        })

    # Distance bands
    df["dist_band"] = pd.cut(df["distance_km"], bins=[0, 3, 6, 10, 100], labels=["0-3 km", "3-6 km", "6-10 km", "10+ km"])
    distance_bands = []
    for band, grp in df.groupby("dist_band", observed=False):
        if len(grp) == 0:
            continue
        distance_bands.append({
            "band": str(band),
            "orders": int(len(grp)),
            "avg_delivery_min": round(float(grp["actual_delivery_min"].mean()), 1),
            "delay_rate_pct": round(float(grp["is_delayed"].mean() * 100.0), 1),
        })

    # Courier analytics (top 15 by volume)
    couriers = []
    for cid, grp in df.groupby("courier_id"):
        if not cid:
            continue
        couriers.append({
            "courier_id": cid,
            "deliveries": int(len(grp)),
            "avg_rating": round(float(grp["courier_rating"].mean()), 2),
            "avg_delivery_min": round(float(grp["actual_delivery_min"].mean()), 1),
            "on_time_pct": round(float((~grp["is_delayed"]).mean() * 100.0), 1),
        })
    couriers.sort(key=lambda r: r["deliveries"], reverse=True)

    # Map overlay points (hubs + sampled drop coordinates)
    hub_points = [
        {
            "type": "outlet_hub",
            "label": o.name,
            "zone": o.zone_name,
            "lat": o.latitude,
            "lng": o.longitude,
            "capacity": o.hourly_capacity,
        }
        for o in outlets
    ]
    drop_points = [
        {
            "type": "order_drop",
            "order_id": r["order_id"],
            "zone": r["zone_name"],
            "lat": r["dest_lat"],
            "lng": r["dest_lng"],
            "risk_score": r["priority_risk_score"],
            "delayed": bool(r["is_delayed"]),
        }
        for _, r in df.dropna(subset=["dest_lat", "dest_lng"]).head(180).iterrows()
    ]

    return {
        "disclosure": "Geographic coordinates & zone clusters represent simulated urban delivery overlays anchored to outlet hubs.",
        "zones": zones,
        "traffic_impact": traffic_impact,
        "distance_bands": distance_bands,
        "couriers": couriers[:15],
        "hub_points": hub_points,
        "drop_points": drop_points,
    }


@router.get("/customers/retention")
def get_customer_retention(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return descriptive customer retention indicators for the tenant."""
    orders = db.query(Order).filter(Order.organization_id == current_user.organization_id).all()
    df = pd.DataFrame([
        {
            "order_id": o.order_id,
            "customer_id": o.customer_id,
            "actual_delivery_min": o.actual_delivery_min or 0.0,
            "satisfaction": o.satisfaction,
            "customer_rating": o.customer_rating,
            "order_value": o.order_value,
        }
        for o in orders
    ])
    return compute_customer_retention_analytics(df, max_profiles=80)


@router.get("/outlets")
def list_outlets(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return outlet list with full performance benchmarking for the tenant."""
    org_id = current_user.organization_id
    rows = (
        db.query(
            Outlet,
            Brand.name.label("brand_name"),
            func.count(Order.id).label("total_orders"),
            func.avg(Order.actual_delivery_min).label("avg_delivery"),
            func.avg(Order.preparation_time_min).label("avg_prep"),
            func.avg(Order.customer_rating).label("avg_rating"),
            func.avg(Order.priority_risk_score).label("avg_risk"),
            func.sum(case((Order.actual_delivery_min > Outlet.sla_target_min, 1), else_=0)).label("sla_breaches"),
            func.sum(Order.order_value).label("gross_revenue"),
        )
        .outerjoin(Brand, Outlet.brand_id == Brand.id)
        .outerjoin(Order, Order.outlet_id == Outlet.id)
        .filter(Outlet.organization_id == org_id)
        .group_by(Outlet.id)
        .all()
    )

    outlets = []
    for o, brand_name, tot, avg_d, avg_p, avg_r, avg_risk, breaches, rev in rows:
        tot_i = int(tot or 0)
        breach_pct = round((int(breaches or 0) / max(1, tot_i)) * 100.0, 1)
        reliability_score = round(max(0.0, min(100.0, 100.0 - breach_pct * 0.7 - max(0.0, float(avg_p or 20) - 20.0) * 1.2)), 1)
        outlets.append({
            "id": o.id,
            "code": o.code,
            "name": o.name,
            "brand_name": brand_name or "Independent",
            "city": o.city,
            "zone_name": o.zone_name,
            "hourly_capacity": o.hourly_capacity,
            "sla_target_min": o.sla_target_min,
            "total_orders": tot_i,
            "avg_delivery_min": round(float(avg_d or 0), 1),
            "avg_prep_min": round(float(avg_p or 0), 1),
            "avg_rating": round(float(avg_r or 0), 2) if avg_r else None,
            "avg_risk_score": round(float(avg_risk or 0), 1),
            "sla_breach_pct": breach_pct,
            "reliability_score": reliability_score,
            "gross_revenue_inr": round(float(rev or 0), 0),
        })

    return {"outlets": outlets}


@router.post("/outlets", status_code=201)
def create_outlet(
    payload: OutletCreateRequest,
    current_user: User = Depends(require_roles(["org_admin", "ops_manager"])),
    db: Session = Depends(get_db),
):
    """Create a new outlet inside the authenticated user's organization."""
    exists = db.query(Outlet).filter(
        Outlet.organization_id == current_user.organization_id,
        Outlet.code == payload.code,
    ).first()
    if exists:
        raise HTTPException(status_code=400, detail="Outlet code already exists in this organization.")

    outlet = Outlet(
        organization_id=current_user.organization_id,
        code=payload.code,
        name=payload.name,
        city=payload.city,
        zone_name=payload.zone_name,
        latitude=payload.latitude,
        longitude=payload.longitude,
        hourly_capacity=payload.hourly_capacity,
        sla_target_min=payload.sla_target_min,
    )
    db.add(outlet)
    db.commit()
    db.refresh(outlet)
    record_audit_event(db, current_user, "CREATE_OUTLET", f"outlet/{outlet.code}", json.dumps({"name": outlet.name}))
    return {"id": outlet.id, "code": outlet.code, "name": outlet.name}
