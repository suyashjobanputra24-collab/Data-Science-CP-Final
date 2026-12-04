"""
Authentication & Session Endpoints for FoodOps AI
Supports JWT login, registration (restricted or org-scoped), and current user profile.
"""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from backend.app.core.security import verify_password, hash_password, create_access_token
from backend.app.core.deps import get_current_user, record_audit_event
from backend.app.db.session import get_db
from backend.app.db.models import User, Organization

router = APIRouter(prefix="/auth", tags=["Authentication"])


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict


class RegisterOrgRequest(BaseModel):
    organization_name: str
    environment_mode: str = "KITCHEN"
    full_name: str
    email: EmailStr
    password: str


def _serialize_user(user: User, org: Organization) -> dict:
    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "organization_id": org.id,
        "organization_name": org.name,
        "organization_slug": org.slug,
        "environment_mode": org.environment_mode,
        "outlet_id": user.outlet_id,
    }


@router.post("/login", response_model=TokenResponse)
def login_json(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email, User.is_active == True).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )
    org = db.query(Organization).filter(Organization.id == user.organization_id).first()
    if not org or not org.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Organization inactive.")

    token = create_access_token(subject=user.email, organization_id=org.id, role=user.role)
    record_audit_event(db, user, "LOGIN", "auth/login", '{"method": "password"}')
    return TokenResponse(access_token=token, user=_serialize_user(user, org))


@router.post("/token", response_model=TokenResponse)
def login_oauth2_form(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    """OAuth2PasswordRequestForm compatibility endpoint for Swagger UI."""
    return login_json(LoginRequest(email=form_data.username, password=form_data.password), db)


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register_organization(payload: RegisterOrgRequest, db: Session = Depends(get_db)):
    """Create a brand new isolated tenant organization and its initial org_admin user."""
    if db.query(User).filter(User.email == payload.email).first():
        raise HTTPException(status_code=400, detail="Email is already registered.")
    slug = payload.organization_name.lower().strip().replace(" ", "-")[:60]
    if db.query(Organization).filter(Organization.slug == slug).first():
        slug = f"{slug}-{db.query(Organization).count() + 1}"

    env_mode = payload.environment_mode.upper()
    if env_mode not in {"KITCHEN", "ENTERPRISE", "HYBRID"}:
        env_mode = "KITCHEN"

    org = Organization(name=payload.organization_name, slug=slug, environment_mode=env_mode)
    db.add(org)
    db.flush()

    user = User(
        organization_id=org.id,
        email=payload.email,
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
        role="org_admin",
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(subject=user.email, organization_id=org.id, role=user.role)
    record_audit_event(db, user, "REGISTER_ORG", f"organization/{org.id}", "{}")
    return TokenResponse(access_token=token, user=_serialize_user(user, org))


@router.get("/me")
def get_me(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    org = db.query(Organization).filter(Organization.id == current_user.organization_id).first()
    return _serialize_user(current_user, org)
