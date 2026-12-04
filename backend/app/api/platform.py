"""
Platform, Assistant, Data Management, Reports, Integrations & Admin API Routes
"""

import io
import json
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
import pandas as pd
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from backend.app.core.deps import get_current_user, require_roles, get_active_org, record_audit_event
from backend.app.core.security import hash_password, generate_api_key
from backend.app.db.session import get_db
from backend.app.db.models import (
    Organization,
    Outlet,
    User,
    Order,
    DatasetImport,
    ApiKey,
    AuditLog,
    IntegrationConfig,
)
from backend.app.services.assistant_service import answer_assistant_query
from backend.app.services.report_service import build_orders_csv_bytes, build_executive_pdf_bytes
from backend.app.services.ml_service import ml_service
from src.config import REQUIRED_COLUMNS

router = APIRouter(tags=["Platform, Assistant & Admin"])


class AssistantQueryRequest(BaseModel):
    query: str


class CreateUserRequest(BaseModel):
    full_name: str
    email: EmailStr
    password: str
    role: str = "analyst"
    outlet_id: Optional[int] = None


class CreateApiKeyRequest(BaseModel):
    name: str
    scopes: str = "read:orders,write:predictions"


class OrgSettingsUpdateRequest(BaseModel):
    name: Optional[str] = None
    environment_mode: Optional[str] = None


class IntegrationToggleRequest(BaseModel):
    status: str


@router.post("/assistant/query")
def query_ai_assistant(
    payload: AssistantQueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Controlled AI Business Assistant querying live tenant data & ML models."""
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    return answer_assistant_query(db, current_user.organization_id, payload.query)


@router.get("/reports/export/csv")
def export_orders_csv(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    csv_bytes = build_orders_csv_bytes(db, current_user.organization_id)
    record_audit_event(db, current_user, "EXPORT_CSV", "reports/csv", "{}")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=foodops_orders_report.csv"},
    )


@router.get("/reports/export/pdf")
def export_executive_pdf(
    current_user: User = Depends(get_current_user),
    org: Organization = Depends(get_active_org),
    db: Session = Depends(get_db),
):
    pdf_bytes = build_executive_pdf_bytes(db, org)
    record_audit_event(db, current_user, "EXPORT_PDF", "reports/pdf", "{}")
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=foodops_executive_report.pdf"},
    )


@router.post("/data-import/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    column_mapping_json: Optional[str] = Form(default="{}"),
    ingest_into_tenant: bool = Form(default=False),
    current_user: User = Depends(require_roles(["org_admin", "ops_manager", "analyst"])),
    db: Session = Depends(get_db),
):
    """
    Upload CSV or Excel dataset, apply optional column mapping, validate schema,
    generate missing-value audit & data preview, and optionally score & ingest into tenant DB.
    """
    filename = file.filename or "upload.csv"
    raw_bytes = await file.read()
    try:
        if filename.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(raw_bytes))
        else:
            df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse file '{filename}': {e}")

    try:
        mapping = json.loads(column_mapping_json or "{}")
    except Exception:
        mapping = {}

    if isinstance(mapping, dict) and mapping:
        df = df.rename(columns=mapping)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    missing_report = {
        str(col): {
            "missing_count": int(df[col].isnull().sum()),
            "missing_pct": round(float(df[col].isnull().mean() * 100.0), 2),
        }
        for col in df.columns
    }

    status_str = "VALIDATED" if len(missing_cols) == 0 else "SCHEMA_WARNING"
    ingested_count = 0

    if ingest_into_tenant and len(missing_cols) == 0 and len(df) > 0:
        ml_service.initialize()
        scored = ml_service.score_dataframe(df.head(500).copy())
        first_outlet = db.query(Outlet).filter(Outlet.organization_id == current_user.organization_id).first()
        for r in scored.itertuples():
            exists = db.query(Order).filter(
                Order.organization_id == current_user.organization_id,
                Order.order_id == str(r.order_id),
            ).first()
            if exists:
                continue
            db.add(Order(
                organization_id=current_user.organization_id,
                outlet_id=first_outlet.id if first_outlet else None,
                order_id=str(r.order_id),
                zone_name=first_outlet.zone_name if first_outlet else "Uploaded Zone",
                order_status="COMPLETED",
                data_source=f"upload:{filename}",
                distance_km=float(r.distance_km),
                preparation_time_min=float(r.preparation_time_min),
                traffic=str(r.traffic),
                weather=str(r.weather),
                hour=int(r.hour),
                number_of_items=int(r.number_of_items),
                order_value=float(r.order_value),
                restaurant_rating=float(r.restaurant_rating),
                courier_rating=float(r.courier_rating),
                estimated_delivery_min=float(r.estimated_delivery_min),
                actual_delivery_min=float(r.actual_delivery_min),
                customer_rating=None if pd.isna(r.customer_rating) else float(r.customer_rating),
                satisfaction=None if pd.isna(r.satisfaction) else str(r.satisfaction),
                predicted_prep_min=float(r.predicted_prep_min),
                predicted_delivery_min=float(r.predicted_delivery_min),
                conformal_lower_min=float(r.conformal_lower_min),
                conformal_upper_min=float(r.conformal_upper_min),
                delay_probability=float(r.delay_probability),
                dissatisfaction_probability=float(r.dissatisfaction_probability),
                priority_risk_score=float(r.priority_risk_score),
                risk_category=str(r.risk_category),
                recommended_action=str(r.recommended_action),
                is_anomaly=bool(r.is_anomaly),
                anomaly_score=float(r.anomaly_score),
                anomaly_reason=str(r.anomaly_reason),
            ))
            ingested_count += 1
        status_str = f"INGESTED_{ingested_count}_ROWS"

    rec = DatasetImport(
        organization_id=current_user.organization_id,
        uploaded_by=current_user.email,
        filename=filename,
        total_rows=int(len(df)),
        valid_rows=int(len(df)) if not missing_cols else 0,
        missing_report_json=json.dumps(missing_report),
        column_mapping_json=json.dumps(mapping),
        status=status_str,
    )
    db.add(rec)
    db.commit()
    record_audit_event(db, current_user, "DATA_IMPORT", f"import/{filename}", json.dumps({"rows": len(df), "status": status_str}))

    preview = df.head(10).where(pd.notnull(df.head(10)), None).to_dict(orient="records")
    return {
        "import_id": rec.id,
        "filename": filename,
        "total_rows": int(len(df)),
        "columns_detected": list(df.columns),
        "missing_required_columns": missing_cols,
        "missing_value_report": missing_report,
        "status": status_str,
        "ingested_rows": ingested_count,
        "preview": preview,
    }


@router.get("/data-import/history")
def list_import_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(DatasetImport)
        .filter(DatasetImport.organization_id == current_user.organization_id)
        .order_by(DatasetImport.created_at.desc())
        .limit(25)
        .all()
    )
    return {
        "imports": [
            {
                "id": r.id,
                "filename": r.filename,
                "uploaded_by": r.uploaded_by,
                "total_rows": r.total_rows,
                "valid_rows": r.valid_rows,
                "status": r.status,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    }


@router.get("/integrations")
def list_integrations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    items = (
        db.query(IntegrationConfig)
        .filter(IntegrationConfig.organization_id == current_user.organization_id)
        .all()
    )
    return {
        "disclosure": "Integrations run in mock/sandbox mode until valid external credentials are configured in backend environment variables.",
        "integrations": [
            {
                "id": i.id,
                "provider_type": i.provider_type,
                "provider_name": i.provider_name,
                "is_mock": i.is_mock,
                "status": i.status,
                "required_env_vars": i.required_env_vars.split(","),
                "config": json.loads(i.config_json or "{}"),
            }
            for i in items
        ],
    }


@router.patch("/integrations/{integration_id}")
def update_integration_status(
    integration_id: int,
    payload: IntegrationToggleRequest,
    current_user: User = Depends(require_roles(["org_admin"])),
    db: Session = Depends(get_db),
):
    item = db.query(IntegrationConfig).filter(
        IntegrationConfig.id == integration_id,
        IntegrationConfig.organization_id == current_user.organization_id,
    ).first()
    if not item:
        raise HTTPException(status_code=404, detail="Integration not found.")
    if payload.status not in {"MOCK_SANDBOX", "READY_FOR_CREDENTIALS", "DISABLED"}:
        raise HTTPException(status_code=400, detail="Unsupported status. Live connections require environment credentials.")
    item.status = payload.status
    db.commit()
    record_audit_event(db, current_user, "UPDATE_INTEGRATION", f"integration/{item.provider_name}", json.dumps({"status": payload.status}))
    return {"id": item.id, "status": item.status}


@router.get("/admin/organization")
def get_organization_settings(
    current_user: User = Depends(get_current_user),
    org: Organization = Depends(get_active_org),
    db: Session = Depends(get_db),
):
    users = db.query(User).filter(User.organization_id == org.id).all()
    keys = db.query(ApiKey).filter(ApiKey.organization_id == org.id).all()
    logs = (
        db.query(AuditLog)
        .filter(AuditLog.organization_id == org.id)
        .order_by(AuditLog.created_at.desc())
        .limit(40)
        .all()
    )
    return {
        "organization": {
            "id": org.id,
            "name": org.name,
            "slug": org.slug,
            "environment_mode": org.environment_mode,
            "plan_tier": org.plan_tier,
        },
        "users": [
            {
                "id": u.id,
                "email": u.email,
                "full_name": u.full_name,
                "role": u.role,
                "is_active": u.is_active,
                "outlet_id": u.outlet_id,
            }
            for u in users
        ],
        "api_keys": [
            {
                "id": k.id,
                "name": k.name,
                "key_prefix": k.key_prefix,
                "scopes": k.scopes,
                "is_active": k.is_active,
                "created_by": k.created_by,
                "created_at": k.created_at.isoformat(),
            }
            for k in keys
        ],
        "audit_logs": [
            {
                "id": l.id,
                "actor_email": l.actor_email,
                "actor_role": l.actor_role,
                "action": l.action,
                "resource": l.resource,
                "details_json": l.details_json,
                "created_at": l.created_at.isoformat(),
            }
            for l in logs
        ],
    }


@router.patch("/admin/organization")
def update_organization_settings(
    payload: OrgSettingsUpdateRequest,
    current_user: User = Depends(require_roles(["org_admin"])),
    org: Organization = Depends(get_active_org),
    db: Session = Depends(get_db),
):
    if payload.name:
        org.name = payload.name
    if payload.environment_mode and payload.environment_mode in {"KITCHEN", "ENTERPRISE", "HYBRID"}:
        org.environment_mode = payload.environment_mode
    db.commit()
    record_audit_event(db, current_user, "UPDATE_ORG", f"organization/{org.id}", json.dumps(payload.model_dump()))
    return {"id": org.id, "name": org.name, "environment_mode": org.environment_mode}


@router.post("/admin/users", status_code=201)
def create_org_user(
    payload: CreateUserRequest,
    current_user: User = Depends(require_roles(["org_admin"])),
    db: Session = Depends(get_db),
):
    allowed_roles = {"org_admin", "ops_manager", "kitchen_manager", "analyst"}
    if payload.role not in allowed_roles:
        raise HTTPException(status_code=400, detail=f"Invalid role. Allowed: {', '.join(allowed_roles)}")
    if db.query(User).filter(User.email == payload.email).first():
        raise HTTPException(status_code=400, detail="Email already exists.")

    u = User(
        organization_id=current_user.organization_id,
        outlet_id=payload.outlet_id,
        email=payload.email,
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
        role=payload.role,
    )
    db.add(u)
    db.commit()
    db.refresh(u)
    record_audit_event(db, current_user, "CREATE_USER", f"user/{u.email}", json.dumps({"role": u.role}))
    return {"id": u.id, "email": u.email, "role": u.role}


@router.post("/admin/api-keys", status_code=201)
def create_org_api_key(
    payload: CreateApiKeyRequest,
    current_user: User = Depends(require_roles(["org_admin"])),
    db: Session = Depends(get_db),
):
    plaintext, prefix, k_hash = generate_api_key()
    key_obj = ApiKey(
        organization_id=current_user.organization_id,
        name=payload.name,
        key_prefix=prefix,
        key_hash=k_hash,
        scopes=payload.scopes,
        created_by=current_user.email,
    )
    db.add(key_obj)
    db.commit()
    db.refresh(key_obj)
    record_audit_event(db, current_user, "CREATE_API_KEY", f"api_key/{prefix}", json.dumps({"name": payload.name}))
    return {
        "id": key_obj.id,
        "name": key_obj.name,
        "key_prefix": prefix,
        "plaintext_key_once": plaintext,
        "warning": "Store this API key securely now. It will not be displayed again.",
    }
