"""
Multi-Tenant SQLAlchemy ORM Schema for FoodOps AI
Covers Organizations, Brands, Outlets, Users (RBAC), Orders (with AI scores),
Intervention Logs, Dataset Imports, API Keys, Audit Logs, and Integrations.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Boolean,
    DateTime,
    ForeignKey,
    Text,
    UniqueConstraint,
    Index,
)
from sqlalchemy.orm import relationship

from backend.app.db.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Organization(Base):
    __tablename__ = "organizations"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(140), nullable=False)
    slug = Column(String(80), unique=True, nullable=False, index=True)
    environment_mode = Column(String(32), default="KITCHEN", nullable=False)  # KITCHEN | ENTERPRISE | HYBRID
    plan_tier = Column(String(32), default="GROWTH", nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    brands = relationship("Brand", back_populates="organization", cascade="all, delete-orphan")
    outlets = relationship("Outlet", back_populates="organization", cascade="all, delete-orphan")
    users = relationship("User", back_populates="organization", cascade="all, delete-orphan")


class Brand(Base):
    __tablename__ = "brands"

    id = Column(Integer, primary_key=True, index=True)
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(120), nullable=False)
    cuisine_type = Column(String(80), default="Multi-Cuisine", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    organization = relationship("Organization", back_populates="brands")
    outlets = relationship("Outlet", back_populates="brand")


class Outlet(Base):
    __tablename__ = "outlets"
    __table_args__ = (
        UniqueConstraint("organization_id", "code", name="uq_outlet_org_code"),
    )

    id = Column(Integer, primary_key=True, index=True)
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    brand_id = Column(Integer, ForeignKey("brands.id", ondelete="SET NULL"), nullable=True)
    code = Column(String(40), nullable=False, index=True)
    name = Column(String(140), nullable=False)
    city = Column(String(80), nullable=False)
    zone_name = Column(String(80), nullable=False)
    latitude = Column(Float, nullable=False, default=12.9716)
    longitude = Column(Float, nullable=False, default=77.5946)
    hourly_capacity = Column(Integer, nullable=False, default=30)
    sla_target_min = Column(Float, nullable=False, default=40.0)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    organization = relationship("Organization", back_populates="outlets")
    brand = relationship("Brand", back_populates="outlets")
    orders = relationship("Order", back_populates="outlet")


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    outlet_id = Column(Integer, ForeignKey("outlets.id", ondelete="SET NULL"), nullable=True)
    email = Column(String(160), unique=True, nullable=False, index=True)
    full_name = Column(String(120), nullable=False)
    hashed_password = Column(String(255), nullable=False)
    # Roles: super_admin | org_admin | ops_manager | kitchen_manager | analyst
    role = Column(String(40), nullable=False, default="analyst")
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    organization = relationship("Organization", back_populates="users")


class Order(Base):
    __tablename__ = "orders"
    __table_args__ = (
        UniqueConstraint("organization_id", "order_id", name="uq_order_org_orderid"),
        Index("ix_orders_org_risk", "organization_id", "priority_risk_score"),
        Index("ix_orders_org_outlet", "organization_id", "outlet_id"),
    )

    id = Column(Integer, primary_key=True, index=True)
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    outlet_id = Column(Integer, ForeignKey("outlets.id", ondelete="SET NULL"), nullable=True)

    order_id = Column(String(40), nullable=False, index=True)
    customer_id = Column(String(40), nullable=True, index=True)
    courier_id = Column(String(40), nullable=True, index=True)
    zone_name = Column(String(80), nullable=True, index=True)
    order_status = Column(String(32), default="COMPLETED", nullable=False)  # PREPARING | IN_TRANSIT | COMPLETED | DELAYED | CANCELLED
    data_source = Column(String(48), default="canonical_prototype", nullable=False)

    # Canonical 14-column attributes
    distance_km = Column(Float, nullable=False)
    preparation_time_min = Column(Float, nullable=False)
    traffic = Column(String(24), nullable=False)
    weather = Column(String(24), nullable=False)
    hour = Column(Integer, nullable=False)
    number_of_items = Column(Integer, nullable=False)
    order_value = Column(Float, nullable=False)
    restaurant_rating = Column(Float, nullable=False)
    courier_rating = Column(Float, nullable=False)
    estimated_delivery_min = Column(Float, nullable=False)
    actual_delivery_min = Column(Float, nullable=True)
    customer_rating = Column(Float, nullable=True)  # Preserved NULL/NaN when unrated
    satisfaction = Column(String(24), nullable=True)

    # Simulated geographical & temporal overlays (explicitly labeled as demo enrichment)
    dest_lat = Column(Float, nullable=True)
    dest_lng = Column(Float, nullable=True)
    order_date = Column(String(16), nullable=True, index=True)

    # AI Intelligence Fields
    predicted_prep_min = Column(Float, nullable=True)
    predicted_delivery_min = Column(Float, nullable=True)
    conformal_lower_min = Column(Float, nullable=True)
    conformal_upper_min = Column(Float, nullable=True)
    delay_probability = Column(Float, nullable=True)
    dissatisfaction_probability = Column(Float, nullable=True)
    priority_risk_score = Column(Float, nullable=True, index=True)
    risk_category = Column(String(32), nullable=True, index=True)
    recommended_action = Column(Text, nullable=True)
    is_anomaly = Column(Boolean, default=False, nullable=False)
    anomaly_score = Column(Float, default=0.0, nullable=False)
    anomaly_reason = Column(String(160), nullable=True)

    # Intervention workflow status
    intervention_status = Column(String(32), default="OPEN", nullable=False)  # OPEN | ACKNOWLEDGED | IN_PROGRESS | RESOLVED | DISMISSED
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    outlet = relationship("Outlet", back_populates="orders")
    interventions = relationship("InterventionLog", back_populates="order", cascade="all, delete-orphan")


class InterventionLog(Base):
    __tablename__ = "intervention_logs"

    id = Column(Integer, primary_key=True, index=True)
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    order_db_id = Column(Integer, ForeignKey("orders.id", ondelete="CASCADE"), nullable=False, index=True)
    actor_email = Column(String(160), nullable=False)
    previous_status = Column(String(32), nullable=False)
    new_status = Column(String(32), nullable=False)
    action_taken = Column(String(200), nullable=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    order = relationship("Order", back_populates="interventions")


class DatasetImport(Base):
    __tablename__ = "dataset_imports"

    id = Column(Integer, primary_key=True, index=True)
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    uploaded_by = Column(String(160), nullable=False)
    filename = Column(String(200), nullable=False)
    total_rows = Column(Integer, nullable=False)
    valid_rows = Column(Integer, nullable=False)
    missing_report_json = Column(Text, nullable=False)
    column_mapping_json = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default="VALIDATED")
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class ApiKey(Base):
    __tablename__ = "api_keys"

    id = Column(Integer, primary_key=True, index=True)
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(100), nullable=False)
    key_prefix = Column(String(24), nullable=False)
    key_hash = Column(String(128), nullable=False, unique=True)
    scopes = Column(String(160), default="read:orders,write:predictions", nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_by = Column(String(160), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    actor_email = Column(String(160), nullable=False)
    actor_role = Column(String(40), nullable=False)
    action = Column(String(80), nullable=False)
    resource = Column(String(120), nullable=False)
    details_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class IntegrationConfig(Base):
    __tablename__ = "integration_configs"

    id = Column(Integer, primary_key=True, index=True)
    organization_id = Column(Integer, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    provider_type = Column(String(40), nullable=False)  # POS | OMS | DELIVERY | MAPS | WEATHER | NOTIFICATIONS
    provider_name = Column(String(80), nullable=False)
    is_mock = Column(Boolean, default=True, nullable=False)
    status = Column(String(32), default="MOCK_SANDBOX", nullable=False)  # MOCK_SANDBOX | READY_FOR_CREDENTIALS | CONNECTED
    required_env_vars = Column(String(255), nullable=False)
    config_json = Column(Text, default="{}", nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
