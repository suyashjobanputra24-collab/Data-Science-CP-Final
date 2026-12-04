"""
FastAPI Dependencies: Authentication, RBAC Authorization, and Strict Tenant Isolation
"""

from typing import List, Callable
from fastapi import Depends, HTTPException, status, Header
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from backend.app.core.security import decode_access_token, hash_api_key
from backend.app.db.session import get_db
from backend.app.db.models import User, Organization, ApiKey, AuditLog

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login", auto_error=False)

ROLE_HIERARCHY = {
    "super_admin": 5,
    "org_admin": 4,
    "ops_manager": 3,
    "kitchen_manager": 2,
    "analyst": 1,
}


def get_current_user(
    token: str = Depends(oauth2_scheme),
    x_api_key: str = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> User:
    """
    Authenticate caller via Bearer JWT token (or optional X-API-Key mapped to org's service user).
    Strictly resolves User & organization_id from verified server credentials.
    """
    if token:
        payload = decode_access_token(token)
        if not payload or "sub" not in payload:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired authentication token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        user = db.query(User).filter(User.email == payload["sub"], User.is_active == True).first()
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account not found or deactivated.",
            )
        return user

    if x_api_key:
        k_hash = hash_api_key(x_api_key)
        api_key_obj = db.query(ApiKey).filter(ApiKey.key_hash == k_hash, ApiKey.is_active == True).first()
        if not api_key_obj:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or revoked API key.",
            )
        user = db.query(User).filter(
            User.organization_id == api_key_obj.organization_id,
            User.is_active == True,
        ).first()
        if not user:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="No active tenant user for API key.")
        return user

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication credentials required.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_roles(allowed_roles: List[str]) -> Callable:
    """Dependency factory enforcing Role-Based Access Control (RBAC)."""
    def _role_guard(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed_roles and current_user.role != "super_admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{current_user.role}' lacks permission. Required: {', '.join(allowed_roles)}.",
            )
        return current_user
    return _role_guard


def get_active_org(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Organization:
    """Resolve the active tenant organization strictly from the authenticated user."""
    org = db.query(Organization).filter(Organization.id == current_user.organization_id).first()
    if not org or not org.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Organization inactive or missing.")
    return org


def record_audit_event(
    db: Session,
    user: User,
    action: str,
    resource: str,
    details: str = "{}",
) -> None:
    """Persist an immutable tenant-scoped audit log entry."""
    entry = AuditLog(
        organization_id=user.organization_id,
        actor_email=user.email,
        actor_role=user.role,
        action=action,
        resource=resource,
        details_json=details,
    )
    db.add(entry)
    db.commit()
