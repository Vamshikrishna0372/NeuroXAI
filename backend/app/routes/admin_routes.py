"""Admin governance routes and model benchmarks endpoint."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config import get_settings
from app.database import get_database, record_audit_log
from app.ml.predictor import NeuroXAIPredictor, get_predictor
from app.routes.scan_routes import serialize_scan_doc
from app.schemas import (
    AdminArtifactsStatusResponse,
    AdminOverviewResponse,
    AdminScanDeleteResponse,
    AdminUserItemResponse,
    ArtifactFileStatus,
    UserRoleUpdateRequest,
    UserRoleUpdateResponse,
    UserStatusToggleResponse,
)
from app.security import require_admin, require_doctor_or_admin
from app.services.cache_service import (
    admin_cache,
    benchmarks_cache,
    invalidate_admin_cache,
)
from app.services.storage_service import StorageService, get_storage_service

admin_router = APIRouter(prefix="/api/admin", tags=["Admin Governance"])
benchmarks_router = APIRouter(prefix="/api", tags=["Benchmarks"])

_CANONICAL_CLASSES = ("Glioma", "Meningioma", "No-Tumor", "Pituitary")


@admin_router.get("/overview", response_model=AdminOverviewResponse)
async def get_admin_overview(
    current_user: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
    predictor: NeuroXAIPredictor = Depends(get_predictor),
) -> AdminOverviewResponse:
    """Aggregate system-wide scan, user, and model telemetry for administrators."""
    cache_key = f"admin_overview:{getattr(db, 'name', 'db')}:{id(db)}:{predictor.is_loaded}:{predictor.selected_features_count}"
    cached = admin_cache.get(cache_key)
    if cached is not None:
        return cached

    users = await db["users"].find({}).to_list(length=5000)
    scans = await db["scans"].find({}).sort("created_at", -1).to_list(length=5000)

    total_users = len(users)
    active_users = sum(1 for u in users if u.get("is_active", True))
    active_doctors = sum(
        1 for u in users if u.get("role") == "doctor" and u.get("is_active", True)
    )

    class_distribution: Dict[str, int] = {cls: 0 for cls in _CANONICAL_CLASSES}
    confidences: List[float] = []
    for scan in scans:
        cls_name = str(scan.get("predicted_class") or "Unknown")
        class_distribution[cls_name] = class_distribution.get(cls_name, 0) + 1
        if scan.get("confidence") is not None:
            confidences.append(float(scan["confidence"]))

    avg_conf = round(sum(confidences) / len(confidences), 2) if confidences else 0.0
    recent_scans = [serialize_scan_doc(doc) for doc in scans[:10]]

    result = AdminOverviewResponse(
        total_scans=len(scans),
        total_users=total_users,
        active_users=active_users,
        active_doctors=active_doctors,
        class_distribution=class_distribution,
        average_confidence=avg_conf,
        model_loaded=predictor.is_loaded,
        selected_features=predictor.selected_features_count,
        total_features=predictor.total_features_count,
        recent_scans=recent_scans,
    )
    admin_cache.set(cache_key, result, ttl_seconds=15.0)
    return result


@admin_router.get("/users", response_model=List[AdminUserItemResponse])
async def list_all_users(
    current_user: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> List[AdminUserItemResponse]:
    """List all registered doctor and admin accounts with their scan counts."""
    cache_key = f"admin_users:{getattr(db, 'name', 'db')}:{id(db)}"
    cached = admin_cache.get(cache_key)
    if cached is not None:
        return cached

    users = await db["users"].find({}).sort("created_at", -1).to_list(length=5000)
    scans = await db["scans"].find({}, {"user_id": 1}).to_list(length=10000)

    counts_by_user: Dict[str, int] = {}
    for scan in scans:
        uid = str(scan.get("user_id") or "")
        if uid:
            counts_by_user[uid] = counts_by_user.get(uid, 0) + 1

    items: List[AdminUserItemResponse] = []
    for user in users:
        uid = str(user["_id"])
        items.append(
            AdminUserItemResponse(
                id=uid,
                full_name=str(user["full_name"]),
                email=str(user["email"]),
                role=str(user["role"]),  # type: ignore[arg-type]
                specialization=str(user.get("specialization") or "Neuroradiology"),
                auth_provider=str(user.get("auth_provider") or "local"),
                is_active=bool(user.get("is_active", True)),
                scan_count=counts_by_user.get(uid, 0),
                created_at=user.get("created_at") or datetime.now(timezone.utc),
            )
        )
    admin_cache.set(cache_key, items, ttl_seconds=15.0)
    return items


@admin_router.patch("/users/{user_id}/toggle", response_model=UserStatusToggleResponse)
async def toggle_user_active_status(
    user_id: str,
    current_user: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> UserStatusToggleResponse:
    """Activate or deactivate a user account (self-deactivation blocked)."""
    try:
        target_oid = ObjectId(user_id)
    except (InvalidId, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid user identifier.",
        ) from exc

    if str(target_oid) == current_user.get("id"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot deactivate their own active session account.",
        )

    target_user = await db["users"].find_one({"_id": target_oid})
    if target_user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User '{user_id}' not found.",
        )

    new_status = not bool(target_user.get("is_active", True))
    await db["users"].update_one(
        {"_id": target_oid},
        {"$set": {"is_active": new_status}},
    )
    invalidate_admin_cache()

    action_label = "activated" if new_status else "deactivated"
    await record_audit_log(
        db,
        action=f"admin.user.{action_label}",
        actor_id=str(current_user["id"]),
        actor_email=str(current_user["email"]),
        target_id=str(target_oid),
        detail=f"{target_user['email']} {action_label}",
    )
    return UserStatusToggleResponse(
        id=str(target_oid),
        email=str(target_user["email"]),
        role=str(target_user["role"]),  # type: ignore[arg-type]
        is_active=new_status,
        message=f"Account {target_user['email']} has been {action_label}.",
    )


@admin_router.patch("/users/{user_id}/role", response_model=UserRoleUpdateResponse)
async def update_user_role(
    user_id: str,
    payload: UserRoleUpdateRequest,
    current_user: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> UserRoleUpdateResponse:
    """Promote or demote a clinician/admin role (self-demotion blocked)."""
    try:
        target_oid = ObjectId(user_id)
    except (InvalidId, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid user identifier.",
        ) from exc

    if str(target_oid) == current_user.get("id") and payload.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot demote their own active session account.",
        )

    target_user = await db["users"].find_one({"_id": target_oid})
    if target_user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User '{user_id}' not found.",
        )

    await db["users"].update_one(
        {"_id": target_oid},
        {"$set": {"role": payload.role}},
    )
    invalidate_admin_cache()
    await record_audit_log(
        db,
        action="admin.user.role",
        actor_id=str(current_user["id"]),
        actor_email=str(current_user["email"]),
        target_id=str(target_oid),
        detail=f"{target_user['email']} -> {payload.role}",
    )

    return UserRoleUpdateResponse(
        id=str(target_oid),
        email=str(target_user["email"]),
        role=payload.role,
        message=f"Updated role for {target_user['email']} to {payload.role.upper()}.",
    )


@admin_router.delete("/scans/{scan_id}", response_model=AdminScanDeleteResponse)
async def admin_delete_scan(
    scan_id: str,
    current_user: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
    storage: StorageService = Depends(get_storage_service),
) -> AdminScanDeleteResponse:
    """Delete a scan record from MongoDB and remove its PNG artifacts from local disk."""
    deleted_doc = await db["scans"].find_one_and_delete({"scan_id": scan_id})
    if deleted_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scan '{scan_id}' not found.",
        )

    deleted_files = 0
    try:
        deleted_files = storage.delete_scan_images(scan_id)
    except ValueError:
        deleted_files = 0

    invalidate_admin_cache()
    await record_audit_log(
        db,
        action="admin.scan.delete",
        actor_id=str(current_user["id"]),
        actor_email=str(current_user["email"]),
        target_id=scan_id,
        detail=f"Deleted scan {scan_id} ({deleted_files} disk artifacts).",
    )
    return AdminScanDeleteResponse(
        scan_id=scan_id,
        deleted_files=deleted_files,
        message=f"Deleted scan {scan_id} from MongoDB and cleaned {deleted_files} disk artifact(s).",
    )


def _build_artifacts_status(predictor: NeuroXAIPredictor) -> AdminArtifactsStatusResponse:
    art_dir = predictor.artifacts_dir
    expected_files = (
        "brain_hybrid_model.keras",
        "gwo_mask.npy",
        "gwo_classifier.pkl",
        "benchmarks.json",
    )
    items: List[ArtifactFileStatus] = []
    for fname in expected_files:
        fpath = art_dir / fname
        exists = fpath.is_file()
        size_bytes = fpath.stat().st_size if exists else 0
        items.append(ArtifactFileStatus(filename=fname, exists=exists, size_bytes=size_bytes))

    return AdminArtifactsStatusResponse(
        model_loaded=predictor.is_loaded,
        selected_features=predictor.selected_features_count,
        total_features=predictor.total_features_count,
        artifacts_dir=str(art_dir.name),
        load_error=predictor.load_error,
        files=items,
    )


@admin_router.get("/artifacts", response_model=AdminArtifactsStatusResponse)
async def get_admin_artifacts_status(
    current_user: Dict[str, Any] = Depends(require_admin),
    predictor: NeuroXAIPredictor = Depends(get_predictor),
) -> AdminArtifactsStatusResponse:
    """Inspect model artifacts directory and in-process predictor status."""
    return _build_artifacts_status(predictor)


@admin_router.post("/artifacts/reload", response_model=AdminArtifactsStatusResponse)
async def reload_admin_artifacts(
    current_user: Dict[str, Any] = Depends(require_admin),
    predictor: NeuroXAIPredictor = Depends(get_predictor),
) -> AdminArtifactsStatusResponse:
    """Reload trained Keras + GWO artifacts in-process from artifacts directory."""
    settings = get_settings()
    predictor.load(settings.ARTIFACTS_DIR)
    invalidate_admin_cache()
    benchmarks_cache.clear()
    return _build_artifacts_status(predictor)


@benchmarks_router.get("/benchmarks")
async def get_model_benchmarks(
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    predictor: NeuroXAIPredictor = Depends(get_predictor),
) -> Dict[str, Any]:
    """Return real exported benchmarks.json (cached 60s) or pending-training status."""
    settings = get_settings()
    bench_path = settings.ARTIFACTS_DIR / "benchmarks.json"
    mtime = bench_path.stat().st_mtime if bench_path.is_file() else 0.0
    cache_key = (
        f"benchmarks:{bench_path}:{mtime}:{predictor.is_loaded}:{predictor.selected_features_count}"
    )
    cached = benchmarks_cache.get(cache_key)
    if cached is not None:
        return cached

    if bench_path.is_file():
        data = json.loads(bench_path.read_text(encoding="utf-8"))
        payload = {
            "benchmarks_available": True,
            "model_loaded": predictor.is_loaded,
            **data,
        }
    else:
        payload = {
            "benchmarks_available": False,
            "model_loaded": predictor.is_loaded,
            "selected_features": predictor.selected_features_count,
            "total_features": predictor.total_features_count,
            "message": (
                "Model benchmarks have not yet been exported to backend/artifacts/benchmarks.json. "
                "Run training/train.py to train the hybrid model and generate benchmarks."
            ),
        }

    benchmarks_cache.set(cache_key, payload, ttl_seconds=60.0)
    return payload
