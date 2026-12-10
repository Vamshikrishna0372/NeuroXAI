"""Password hashing (bcrypt), JWT issuance/decoding, and 2-role RBAC guards."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from motor.motor_asyncio import AsyncIOMotorDatabase
from passlib.context import CryptContext

from app.config import get_settings
from app.database import get_database
from app.schemas import UserResponse

_pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
_bearer_scheme = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return _pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against its stored bcrypt hash."""
    if not plain_password or not hashed_password:
        return False
    return _pwd_context.verify(plain_password, hashed_password)


def create_access_token(
    user_id: str,
    email: str,
    role: str,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Create a signed HS256 JWT access token."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    expire = now + (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> Dict[str, Any]:
    """Decode and validate an HS256 JWT token, raising HTTP 401 on failure."""
    settings = get_settings()
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET,
            algorithms=[settings.JWT_ALGORITHM],
        )
    except JWTError as exc:
        raise credentials_exc from exc

    if not payload.get("sub"):
        raise credentials_exc
    return payload


def serialize_user_doc(user_doc: Dict[str, Any]) -> UserResponse:
    """Convert a MongoDB user document into a public UserResponse schema."""
    created_at = user_doc.get("created_at") or datetime.now(timezone.utc)
    auth_provider = str(user_doc.get("auth_provider") or "").strip().lower()
    if not auth_provider:
        auth_provider = (
            "google"
            if user_doc.get("google_sub") and not user_doc.get("hashed_password")
            else "local"
        )
    return UserResponse(
        id=str(user_doc["_id"]),
        full_name=str(user_doc["full_name"]),
        email=str(user_doc["email"]),
        role=str(user_doc["role"]),  # type: ignore[arg-type]
        specialization=str(user_doc.get("specialization") or "Neuroradiology"),
        auth_provider=auth_provider,
        is_active=bool(user_doc.get("is_active", True)),
        created_at=created_at,
    )


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> Dict[str, Any]:
    """Resolve authenticated active user from Bearer JWT + MongoDB."""
    unauthorized_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication credentials were not provided or are invalid.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or not credentials.credentials:
        raise unauthorized_exc

    payload = decode_access_token(credentials.credentials)
    user_id_str = str(payload["sub"])

    try:
        object_id = ObjectId(user_id_str)
    except (InvalidId, TypeError) as exc:
        raise unauthorized_exc from exc

    user_doc = await db["users"].find_one({"_id": object_id})
    if user_doc is None:
        raise unauthorized_exc

    if not user_doc.get("is_active", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is deactivated. Contact an administrator.",
        )

    user_doc["id"] = str(user_doc["_id"])
    return user_doc


def require_doctor_or_admin(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Allow active doctor or admin accounts."""
    if current_user.get("role") not in {"doctor", "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Clinician or administrator role required.",
        )
    return current_user


def require_admin(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Restrict access strictly to active administrator accounts."""
    if current_user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator privileges required.",
        )
    return current_user
