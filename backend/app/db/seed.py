"""
Idempotent Database Seed Script for FoodOps AI
Populates:
- Organization 1: CloudBite Kitchens (Default Demo Tenant — Kitchen & Multi-Brand Operator)
- Organization 2: MetroEats Network (Secondary Tenant — Enterprise Aggregator, proving tenant isolation)
- Demo RBAC Users across all 5 roles
- Outlets across urban delivery zones with coordinates (explicitly labeled as simulated demo coordinates)
- Canonical 5,500 orders scored through FoodOpsMLService
- Default mock integration configurations
"""

import json
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from backend.app.core.security import hash_password, generate_api_key
from backend.app.db.models import (
    Organization,
    Brand,
    Outlet,
    User,
    Order,
    ApiKey,
    IntegrationConfig,
    InterventionLog,
)
from backend.app.services.ml_service import ml_service
from src.demand_forecasting import attach_simulated_operational_dates
from src.config import RANDOM_SEED


OUTLET_DEFINITIONS_ORG1 = [
    {
        "code": "OUT-BLR-KOR",
        "name": "CloudBite Koramangala Hub",
        "city": "Bengaluru",
        "zone_name": "Koramangala",
        "lat": 12.9352,
        "lng": 77.6245,
        "capacity": 32,
        "sla": 40.0,
        "brand": "Biryani Atelier",
    },
    {
        "code": "OUT-BLR-IND",
        "name": "CloudBite Indiranagar Central",
        "city": "Bengaluru",
        "zone_name": "Indiranagar",
        "lat": 12.9784,
        "lng": 77.6408,
        "capacity": 28,
        "sla": 40.0,
        "brand": "Wok & Flame",
    },
    {
        "code": "OUT-BLR-HSR",
        "name": "CloudBite HSR Express",
        "city": "Bengaluru",
        "zone_name": "HSR Layout",
        "lat": 12.9121,
        "lng": 77.6446,
        "capacity": 26,
        "sla": 40.0,
        "brand": "Biryani Atelier",
    },
    {
        "code": "OUT-MUM-BAN",
        "name": "CloudBite Bandra Kitchen",
        "city": "Mumbai",
        "zone_name": "Bandra West",
        "lat": 19.0596,
        "lng": 72.8295,
        "capacity": 35,
        "sla": 40.0,
        "brand": "Artisan Crust",
    },
]

OUTLET_DEFINITIONS_ORG2 = [
    {
        "code": "ENT-DEL-CP",
        "name": "MetroEats Connaught Zone",
        "city": "New Delhi",
        "zone_name": "Connaught Place",
        "lat": 28.6315,
        "lng": 77.2167,
        "capacity": 45,
        "sla": 40.0,
        "brand": "Metro Partner Grid",
    },
    {
        "code": "ENT-DEL-GGN",
        "name": "MetroEats CyberHub Zone",
        "city": "Gurugram",
        "zone_name": "Cyber City",
        "lat": 28.4950,
        "lng": 77.0895,
        "capacity": 42,
        "sla": 40.0,
        "brand": "Metro Partner Grid",
    },
]


def _seed_integrations(db: Session, org_id: int) -> None:
    providers = [
        ("POS", "Petpooja / UrbanPiper POS", True, "MOCK_SANDBOX", "POS_API_KEY,POS_MERCHANT_SECRET", {"sync_mode": "webhook_simulated", "menu_sync": True}),
        ("OMS", "Swiggy / Zomato Partner Feed", True, "MOCK_SANDBOX", "AGGREGATOR_CLIENT_ID,AGGREGATOR_CLIENT_SECRET", {"webhook_events": ["order.created", "order.dispatched"]}),
        ("DELIVERY", "Shadowfax / Porter Fleet API", True, "READY_FOR_CREDENTIALS", "FLEET_API_TOKEN,FLEET_WEBHOOK_SECRET", {"auto_assign": False, "human_approval_required": True}),
        ("MAPS", "Google Maps Distance Matrix / Mapbox", True, "READY_FOR_CREDENTIALS", "MAPS_API_KEY", {"traffic_model": "best_guess"}),
        ("WEATHER", "OpenWeatherMap Live Conditions", True, "READY_FOR_CREDENTIALS", "OPENWEATHER_API_KEY", {"polling_interval_min": 15}),
        ("NOTIFICATIONS", "Twilio SMS & WhatsApp Business", True, "READY_FOR_CREDENTIALS", "TWILIO_ACCOUNT_SID,TWILIO_AUTH_TOKEN,WHATSAPP_FROM", {"proactive_eta_alerts": False}),
    ]
    for p_type, p_name, is_mock, status, env_vars, cfg in providers:
        db.add(IntegrationConfig(
            organization_id=org_id,
            provider_type=p_type,
            provider_name=p_name,
            is_mock=is_mock,
            status=status,
            required_env_vars=env_vars,
            config_json=json.dumps(cfg),
        ))


def seed_database_if_empty(db: Session) -> bool:
    """Populate initial organizations, users, outlets, and scored canonical orders if DB is empty."""
    if db.query(Organization).count() > 0:
        return False

    ml_service.initialize()
    df_clean = ml_service.df_clean.copy()

    # 1. Create Primary Organization (CloudBite Kitchens)
    org1 = Organization(
        name="CloudBite Kitchens",
        slug="cloudbite-kitchens",
        environment_mode="HYBRID",
        plan_tier="ENTERPRISE",
    )
    db.add(org1)
    db.flush()

    brands_org1 = {}
    for b_name, cuisine in [("Biryani Atelier", "North Indian & Mughlai"), ("Wok & Flame", "Pan-Asian"), ("Artisan Crust", "Wood-Fired Pizza")]:
        b = Brand(organization_id=org1.id, name=b_name, cuisine_type=cuisine)
        db.add(b)
        db.flush()
        brands_org1[b_name] = b

    outlets_org1 = []
    for od in OUTLET_DEFINITIONS_ORG1:
        o = Outlet(
            organization_id=org1.id,
            brand_id=brands_org1[od["brand"]].id,
            code=od["code"],
            name=od["name"],
            city=od["city"],
            zone_name=od["zone_name"],
            latitude=od["lat"],
            longitude=od["lng"],
            hourly_capacity=od["capacity"],
            sla_target_min=od["sla"],
        )
        db.add(o)
        db.flush()
        outlets_org1.append(o)

    # Demo Users for Org 1
    demo_pw = hash_password("FoodOps@2026")
    users_org1 = [
        ("admin@foodops.ai", "Aarav Mehta (Super Admin)", "super_admin", None),
        ("orgadmin@cloudbite.ai", "Priya Nair (Org Admin)", "org_admin", None),
        ("ops@cloudbite.ai", "Rohan Kulkarni (Ops Manager)", "ops_manager", None),
        ("kitchen@cloudbite.ai", "Chef Vikram Rao (Kitchen Manager)", "kitchen_manager", outlets_org1[0].id),
        ("analyst@cloudbite.ai", "Neha Sharma (Data Analyst)", "analyst", None),
    ]
    for email, name, role, outlet_id in users_org1:
        db.add(User(
            organization_id=org1.id,
            outlet_id=outlet_id,
            email=email,
            full_name=name,
            hashed_password=demo_pw,
            role=role,
        ))

    _, prefix1, k_hash1 = generate_api_key()
    db.add(ApiKey(
        organization_id=org1.id,
        name="Default CloudBite Ingestion Key",
        key_prefix=prefix1,
        key_hash=k_hash1,
        created_by="admin@foodops.ai",
    ))
    _seed_integrations(db, org1.id)

    # 2. Create Second Tenant Organization (MetroEats Network) to verify strict tenant isolation
    org2 = Organization(
        name="MetroEats Aggregator Network",
        slug="metroeats-network",
        environment_mode="ENTERPRISE",
        plan_tier="ENTERPRISE",
    )
    db.add(org2)
    db.flush()

    b2 = Brand(organization_id=org2.id, name="Metro Partner Grid", cuisine_type="Multi-Restaurant Network")
    db.add(b2)
    db.flush()

    outlets_org2 = []
    for od in OUTLET_DEFINITIONS_ORG2:
        o = Outlet(
            organization_id=org2.id,
            brand_id=b2.id,
            code=od["code"],
            name=od["name"],
            city=od["city"],
            zone_name=od["zone_name"],
            latitude=od["lat"],
            longitude=od["lng"],
            hourly_capacity=od["capacity"],
            sla_target_min=od["sla"],
        )
        db.add(o)
        db.flush()
        outlets_org2.append(o)

    db.add(User(
        organization_id=org2.id,
        email="ops@metroeats.ai",
        full_name="Kabir Malhotra (MetroEats Ops)",
        hashed_password=demo_pw,
        role="org_admin",
    ))
    _seed_integrations(db, org2.id)

    # 3. Score Canonical 5,500 Orders & Assign to Tenants (First 5,000 -> Org 1, Last 500 -> Org 2)
    scored_df = ml_service.score_dataframe(df_clean)
    scored_df = attach_simulated_operational_dates(scored_df, n_days=30, seed=RANDOM_SEED)

    rng = np.random.default_rng(RANDOM_SEED)
    n_total = len(scored_df)

    # Simulated customer IDs (900 repeat customers) and 120 couriers
    sim_customers = [f"CUST-{1000 + int(x)}" for x in rng.integers(0, 900, size=n_total)]
    sim_couriers = [f"RIDER-{200 + int(x)}" for x in rng.integers(0, 120, size=n_total)]

    org1_split = 5000
    order_objects = []
    for idx in range(n_total):
        row = scored_df.iloc[idx]
        is_org1 = idx < org1_split
        target_org = org1 if is_org1 else org2
        pool_outlets = outlets_org1 if is_org1 else outlets_org2

        # Bias slightly realistic outlet assignment so outlets differ authentically
        outlet_idx = int((idx + int(row["hour"])) % len(pool_outlets))
        chosen_outlet = pool_outlets[outlet_idx]

        # Simulated destination coordinates near outlet within ~distance_km
        angle = float(rng.uniform(0, 2 * np.pi))
        deg_offset = float(row["distance_km"]) / 111.0
        dest_lat = round(chosen_outlet.latitude + deg_offset * np.cos(angle), 5)
        dest_lng = round(chosen_outlet.longitude + deg_offset * np.sin(angle), 5)

        # Latest 80 orders in Org 1 treated as live/active operational feed
        if is_org1 and idx >= org1_split - 80:
            if row["priority_risk_score"] >= 70:
                status = "PREPARING"
            elif idx % 2 == 0:
                status = "IN_TRANSIT"
            else:
                status = "PREPARING"
        else:
            status = "DELAYED" if float(row["actual_delivery_min"]) > 40.0 else "COMPLETED"

        order_objects.append(Order(
            organization_id=target_org.id,
            outlet_id=chosen_outlet.id,
            order_id=str(row["order_id"]),
            customer_id=sim_customers[idx],
            courier_id=sim_couriers[idx],
            zone_name=chosen_outlet.zone_name,
            order_status=status,
            data_source="canonical_prototype_5500",
            distance_km=float(row["distance_km"]),
            preparation_time_min=float(row["preparation_time_min"]),
            traffic=str(row["traffic"]),
            weather=str(row["weather"]),
            hour=int(row["hour"]),
            number_of_items=int(row["number_of_items"]),
            order_value=float(row["order_value"]),
            restaurant_rating=float(row["restaurant_rating"]),
            courier_rating=float(row["courier_rating"]),
            estimated_delivery_min=float(row["estimated_delivery_min"]),
            actual_delivery_min=float(row["actual_delivery_min"]),
            customer_rating=None if pd.isna(row["customer_rating"]) else float(row["customer_rating"]),
            satisfaction=None if pd.isna(row["satisfaction"]) else str(row["satisfaction"]),
            dest_lat=dest_lat,
            dest_lng=dest_lng,
            order_date=str(row["sim_date"]),
            predicted_prep_min=float(row["predicted_prep_min"]),
            predicted_delivery_min=float(row["predicted_delivery_min"]),
            conformal_lower_min=float(row["conformal_lower_min"]),
            conformal_upper_min=float(row["conformal_upper_min"]),
            delay_probability=float(row["delay_probability"]),
            dissatisfaction_probability=float(row["dissatisfaction_probability"]),
            priority_risk_score=float(row["priority_risk_score"]),
            risk_category=str(row["risk_category"]),
            recommended_action=str(row["recommended_action"]),
            is_anomaly=bool(row["is_anomaly"]),
            anomaly_score=float(row["anomaly_score"]),
            anomaly_reason=str(row["anomaly_reason"]),
            intervention_status="OPEN",
        ))

    db.bulk_save_objects(order_objects)
    db.commit()

    # Add 3 realistic sample intervention logs for Org 1
    top_critical = (
        db.query(Order)
        .filter(Order.organization_id == org1.id, Order.priority_risk_score >= 70)
        .order_by(Order.priority_risk_score.desc())
        .limit(3)
        .all()
    )
    for idx_i, ord_obj in enumerate(top_critical):
        new_st = "IN_PROGRESS" if idx_i == 0 else "ACKNOWLEDGED"
        ord_obj.intervention_status = new_st
        db.add(InterventionLog(
            organization_id=org1.id,
            order_db_id=ord_obj.id,
            actor_email="ops@cloudbite.ai",
            previous_status="OPEN",
            new_status=new_st,
            action_taken="Reviewed kitchen backlog & alerted dispatch lead",
            notes="Seeded demonstration intervention record.",
        ))

    db.commit()
    return True
