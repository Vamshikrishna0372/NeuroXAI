"""Authentication routes (/api/auth/register, /api/auth/login, /api/auth/me)."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict

import requests
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, status
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo.errors import DuplicateKeyError

from app.config import get_settings
from app.database import get_database
from app.schemas import (
    GoogleAuthRequest,
    PasswordChangeRequest,
    PasswordChangeResponse,
    ProfileUpdateRequest,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from app.security import (
    create_access_token,
    get_current_user,
    hash_password,
    serialize_user_doc,
    verify_password,
)
from app.services.cache_service import invalidate_admin_cache

router = APIRouter(prefix="/api/auth", tags=["Authentication"])
logger = logging.getLogger(__name__)


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_doctor(
    payload: UserRegisterRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> TokenResponse:
    """Register a new doctor account (admin self-registration is prohibited)."""
    normalized_email = payload.email.strip().lower()
    users = db["users"]

    existing = await users.find_one({"email": normalized_email})
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user_doc: Dict[str, Any] = {
        "full_name": payload.full_name.strip(),
        "email": normalized_email,
        "hashed_password": hash_password(payload.password),
        "role": "doctor",
        "specialization": payload.specialization.strip() or "Neuroradiology",
        "is_active": True,
        "created_at": datetime.now(timezone.utc),
    }

    try:
        insert_res = await users.insert_one(user_doc)
        user_doc["_id"] = insert_res.inserted_id
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc

    user_id = str(user_doc["_id"])
    token = create_access_token(
        user_id=user_id,
        email=normalized_email,
        role="doctor",
    )
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        user=serialize_user_doc(user_doc),
    )


@router.post("/login", response_model=TokenResponse)
async def login_user(
    payload: UserLoginRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> TokenResponse:
    """Authenticate doctor or admin credentials and issue a Bearer JWT."""
    normalized_email = payload.email.strip().lower()
    user_doc = await db["users"].find_one({"email": normalized_email})

    if user_doc is None or not verify_password(payload.password, user_doc.get("hashed_password", "")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user_doc.get("is_active", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is deactivated. Contact an administrator.",
        )

    user_id = str(user_doc["_id"])
    token = create_access_token(
        user_id=user_id,
        email=normalized_email,
        role=str(user_doc["role"]),
    )
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        user=serialize_user_doc(user_doc),
    )


def _verify_google_access_token(access_token_str: str, expected_client_id: str) -> Dict[str, Any]:
    """Verify a Google OAuth2 access token via tokeninfo audience check and userinfo."""
    tokeninfo_resp = requests.get(
        "https://oauth2.googleapis.com/tokeninfo",
        params={"access_token": access_token_str},
        timeout=8,
    )
    if tokeninfo_resp.status_code != 200:
        raise ValueError("invalid_access_token")

    tokeninfo = tokeninfo_resp.json()
    token_aud = str(tokeninfo.get("aud") or tokeninfo.get("azp") or "").strip().strip("\"'")
    if token_aud != expected_client_id:
        raise ValueError("audience_mismatch")

    userinfo_resp = requests.get(
        "https://www.googleapis.com/oauth2/v3/userinfo",
        headers={"Authorization": f"Bearer {access_token_str}"},
        timeout=8,
    )
    if userinfo_resp.status_code != 200:
        raise ValueError("userinfo_failed")

    userinfo = userinfo_resp.json()
    email_verified_raw = userinfo.get("email_verified", tokeninfo.get("email_verified"))
    email_verified = (
        email_verified_raw is True or str(email_verified_raw).strip().lower() == "true"
    )
    return {
        "email": userinfo.get("email") or tokeninfo.get("email"),
        "email_verified": email_verified,
        "sub": userinfo.get("sub") or tokeninfo.get("sub") or "",
        "name": userinfo.get("name") or "",
    }


@router.post("/google", response_model=TokenResponse)
async def authenticate_with_google(
    payload: GoogleAuthRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> TokenResponse:
    """Cryptographically verify a Google ID token or OAuth2 access token and issue a NeuroXAI Bearer JWT."""
    settings = get_settings()
    client_id = settings.GOOGLE_CLIENT_ID.strip().strip("\"'")
    if not client_id:
        logger.warning("Google OAuth rejected: reason=missing_google_client_id")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google OAuth missing_google_client_id: GOOGLE_CLIENT_ID is empty on backend.",
        )

    token_str = (payload.credential or payload.id_token or "").strip()
    access_token_str = (payload.access_token or "").strip()
    try:
        if token_str:
            id_info = await asyncio.to_thread(
                id_token.verify_oauth2_token,
                token_str,
                google_requests.Request(),
                client_id,
                clock_skew_in_seconds=10,
            )
        else:
            id_info = await asyncio.to_thread(
                _verify_google_access_token,
                access_token_str,
                client_id,
            )
    except Exception as exc:
        err_lower = str(exc).lower()
        if "audience" in err_lower or "aud" in err_lower or "wrong recipient" in err_lower:
            reason = "audience_mismatch"
            detail_msg = (
                "Google Client ID audience mismatch (audience_mismatch): "
                "verify GOOGLE_CLIENT_ID matches VITE_GOOGLE_CLIENT_ID."
            )
        elif "expired" in err_lower or "too late" in err_lower or "used too early" in err_lower:
            reason = "expired_token"
            detail_msg = "Google OAuth expired_token: credential expired. Please sign in with Google again."
        else:
            reason = "invalid_token"
            detail_msg = "Google OAuth invalid_token: token could not be verified."
        logger.warning("Google OAuth rejected: reason=%s", reason)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=detail_msg,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if not id_info.get("email_verified") or not id_info.get("email"):
        logger.warning("Google OAuth rejected: reason=email_unverified")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google account email is not verified.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    normalized_email = str(id_info["email"]).strip().lower()
    google_sub = str(id_info.get("sub") or "").strip()
    google_name = str(id_info.get("name") or normalized_email.split("@")[0]).strip()

    users = db["users"]
    user_doc = await users.find_one({"email": normalized_email})

    if user_doc is not None:
        if not user_doc.get("is_active", False):
            logger.warning("Google OAuth rejected: reason=account_deactivated")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is deactivated. Contact an administrator.",
            )
        if google_sub and not user_doc.get("google_sub"):
            await users.update_one(
                {"_id": user_doc["_id"]},
                {"$set": {"google_sub": google_sub}},
            )
            user_doc["google_sub"] = google_sub
    else:
        user_doc = {
            "full_name": google_name,
            "email": normalized_email,
            "hashed_password": "",
            "role": "doctor",
            "auth_provider": "google",
            "google_sub": google_sub,
            "specialization": "Neuro-Oncology & Radiology",
            "is_active": True,
            "created_at": datetime.now(timezone.utc),
        }
        try:
            insert_res = await users.insert_one(user_doc)
            user_doc["_id"] = insert_res.inserted_id
            invalidate_admin_cache()
        except DuplicateKeyError:
            user_doc = await users.find_one({"email": normalized_email})
            if user_doc is None:
                raise

    user_id = str(user_doc["_id"])
    token = create_access_token(
        user_id=user_id,
        email=normalized_email,
        role=str(user_doc["role"]),
    )
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        user=serialize_user_doc(user_doc),
    )


@router.get("/me", response_model=UserResponse)
async def get_authenticated_profile(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> UserResponse:
    """Validate active JWT session and return the authenticated user profile."""
    return serialize_user_doc(current_user)


@router.patch("/profile", response_model=UserResponse)
async def update_authenticated_profile(
    payload: ProfileUpdateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> UserResponse:
    """Update authenticated clinician's full name and clinical specialization."""
    updates: Dict[str, Any] = {
        "full_name": payload.full_name.strip(),
    }
    if payload.specialization is not None and payload.specialization.strip():
        updates["specialization"] = payload.specialization.strip()

    user_oid = ObjectId(current_user["id"])
    await db["users"].update_one({"_id": user_oid}, {"$set": updates})
    updated_doc = await db["users"].find_one({"_id": user_oid})
    if updated_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Authenticated user record no longer exists.",
        )

    invalidate_admin_cache()
    return serialize_user_doc(updated_doc)


@router.patch("/password", response_model=PasswordChangeResponse)
async def change_authenticated_password(
    payload: PasswordChangeRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> PasswordChangeResponse:
    """Verify current password and update bcrypt hashed password in MongoDB."""
    user_oid = ObjectId(current_user["id"])
    user_doc = await db["users"].find_one({"_id": user_oid})
    if user_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Authenticated user record not found.",
        )

    stored_hash = str(user_doc.get("hashed_password") or "")
    if not stored_hash:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Google OAuth accounts without a local password cannot change password here.",
        )

    if not verify_password(payload.current_password, stored_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )

    new_hash = hash_password(payload.new_password)
    await db["users"].update_one(
        {"_id": user_oid},
        {"$set": {"hashed_password": new_hash}},
    )
    return PasswordChangeResponse(message="Password updated successfully")
