"""Scan diagnosis, history, artifact stress-test, clinical notes, and PDF export routes."""

from __future__ import annotations

import asyncio
import io
import json
import re
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.database import get_database, record_audit_log
from app.ml.predictor import CLASS_DISPLAY_MAP, NeuroXAIPredictor, get_predictor
from app.ml.preprocessing import preprocess_bytes_with_stages
from app.schemas import (
    AdminScanDeleteResponse,
    ClinicalNotesUpdateRequest,
    GradcamMetrics,
    LesionAnnotation,
    PeerReviewUpdateRequest,
    ScanAnnotationsUpdateRequest,
    ScanRecordResponse,
    StressTestRequest,
    StressTestResponse,
)
from app.security import require_doctor_or_admin
from app.services.cache_service import invalidate_admin_cache
from app.services.pdf_service import generate_scan_report_pdf
from app.services.storage_service import (
    StorageService,
    array_to_png_data_url,
    get_storage_service,
)

router = APIRouter(prefix="/api", tags=["Diagnostics & Scans"])

ALLOWED_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".dcm"})
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


def serialize_scan_doc(
    doc: Dict[str, Any],
    stages_data_urls: Optional[Dict[str, str]] = None,
) -> ScanRecordResponse:
    """Convert a MongoDB scan document into a public ScanRecordResponse schema."""
    raw_gm = doc.get("gradcam_metrics")
    gradcam_metrics = GradcamMetrics(**raw_gm) if isinstance(raw_gm, dict) else None
    raw_ann = doc.get("lesion_annotations") or []
    lesion_annotations = [
        LesionAnnotation(**item) for item in raw_ann if isinstance(item, dict)
    ]
    return ScanRecordResponse(
        id=str(doc["_id"]),
        scan_id=str(doc["scan_id"]),
        scan_code=str(doc.get("scan_code") or doc["scan_id"]),
        user_id=str(doc["user_id"]),
        doctor_name=str(doc.get("doctor_name") or "Attending Radiologist"),
        doctor_email=str(doc.get("doctor_email") or "clinician@neuroxai.local"),
        patient_label=str(doc.get("patient_label") or "Anonymous"),
        tesla_strength=str(doc.get("tesla_strength") or "3.0T"),
        original_filename=str(doc.get("original_filename") or "scan.png"),
        predicted_class=str(doc["predicted_class"]),
        confidence=float(doc["confidence"]),
        probabilities={str(k): float(v) for k, v in dict(doc.get("probabilities") or {}).items()},
        selected_features=int(doc.get("selected_features") or 0),
        total_features=int(doc.get("total_features") or 512),
        inference_time_ms=float(doc.get("inference_time_ms") or 0.0),
        raw_image_url=str(doc["raw_image_url"]),
        clahe_image_url=str(doc["clahe_image_url"]),
        gradcam_image_url=str(doc["gradcam_image_url"]),
        gradcam_metrics=gradcam_metrics,
        stages_data_urls=stages_data_urls,
        clinical_notes=str(doc.get("clinical_notes") or ""),
        lesion_annotations=lesion_annotations,
        peer_review_flagged=bool(doc.get("peer_review_flagged", False)),
        peer_review_note=doc.get("peer_review_note"),
        created_at=doc.get("created_at") or datetime.now(timezone.utc),
        updated_at=doc.get("updated_at"),
    )


async def _fetch_authorized_scan(
    scan_id: str,
    current_user: Dict[str, Any],
    db: AsyncIOMotorDatabase,
) -> Dict[str, Any]:
    """Fetch a scan by scan_id and enforce doctor own-scan vs. admin global RBAC."""
    scan_doc = await db["scans"].find_one({"scan_id": scan_id})
    if scan_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scan '{scan_id}' not found.",
        )

    if current_user.get("role") != "admin" and scan_doc.get("user_id") != current_user.get("id"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access another clinician's scan.",
        )
    return scan_doc


@router.post(
    "/analyze",
    response_model=ScanRecordResponse,
    status_code=status.HTTP_201_CREATED,
)
@router.post(
    "/predict",
    response_model=ScanRecordResponse,
    status_code=status.HTTP_201_CREATED,
)
async def analyze_mri_scan(
    file: UploadFile = File(...),
    scan_code: Optional[str] = Form(default=None),
    patient_label: Optional[str] = Form(default=None),
    tesla_strength: str = Form(default="3.0T"),
    clinical_notes: str = Form(default=""),
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
    predictor: NeuroXAIPredictor = Depends(get_predictor),
    storage: StorageService = Depends(get_storage_service),
) -> ScanRecordResponse:
    """Upload a brain MRI scan, run 4-stage preprocessing + Hybrid/GWO + Grad-CAM, and persist."""
    filename = (file.filename or "scan.png").strip()
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported MRI file format '{suffix}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded MRI file is empty.",
        )
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded MRI exceeds maximum allowed size of 25 MB.",
        )

    try:
        result = await asyncio.to_thread(predictor.predict_from_bytes, file_bytes, filename)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    scan_id = f"SCN-{uuid.uuid4().hex[:8].upper()}"
    resolved_scan_code = (scan_code or "").strip() or scan_id
    resolved_patient = (patient_label or "").strip() or f"PT-{scan_id[-6:]}"
    resolved_tesla = (
        str(result.get("dicom_field_strength") or "").strip()
        or (tesla_strength or "3.0T").strip()
    )
    resolved_notes = (clinical_notes or "").strip()

    stages = result["stages"]
    saved_paths = await asyncio.to_thread(
        storage.save_scan_images,
        scan_id,
        stages["original"],
        stages["clahe"],
        stages["gradcam"],
    )

    stages_data_urls = {
        "original": array_to_png_data_url(stages["original"]),
        "resized": array_to_png_data_url(stages["resized"]),
        "denoised": array_to_png_data_url(stages["denoised"]),
        "clahe": array_to_png_data_url(stages["clahe"]),
        "gradcam": array_to_png_data_url(stages["gradcam"]),
    }

    now = datetime.now(timezone.utc)
    scan_doc: Dict[str, Any] = {
        "scan_id": scan_id,
        "scan_code": resolved_scan_code,
        "user_id": current_user["id"],
        "doctor_name": current_user["full_name"],
        "doctor_email": current_user["email"],
        "patient_label": resolved_patient,
        "tesla_strength": resolved_tesla,
        "original_filename": filename,
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "selected_features": result["selected_features"],
        "total_features": result["total_features"],
        "inference_time_ms": result["inference_time_ms"],
        "raw_image_url": saved_paths["raw_url"],
        "clahe_image_url": saved_paths["clahe_url"],
        "gradcam_image_url": saved_paths["gradcam_url"],
        "gradcam_metrics": result.get("gradcam_metrics"),
        "clinical_notes": resolved_notes,
        "lesion_annotations": [],
        "peer_review_flagged": False,
        "peer_review_note": None,
        "created_at": now,
        "updated_at": now,
    }

    insert_res = await db["scans"].insert_one(scan_doc)
    scan_doc["_id"] = insert_res.inserted_id
    invalidate_admin_cache()
    await record_audit_log(
        db,
        action="scan.predict",
        actor_id=str(current_user["id"]),
        actor_email=str(current_user["email"]),
        target_id=scan_id,
        detail=f"{result['predicted_class']} ({result['confidence']:.2f}%)",
    )
    return serialize_scan_doc(scan_doc, stages_data_urls=stages_data_urls)


@router.get("/history", response_model=List[ScanRecordResponse])
async def get_scan_history(
    tumor_class: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    flagged_only: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=500),
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> List[ScanRecordResponse]:
    """Return scan history scoped strictly to own scans (doctor) or all scans (admin)."""
    query: Dict[str, Any] = {}
    if current_user.get("role") == "doctor":
        query["user_id"] = current_user["id"]

    if flagged_only:
        query["peer_review_flagged"] = True

    if tumor_class and tumor_class.strip():
        normalized_cls = CLASS_DISPLAY_MAP.get(
            tumor_class.strip().lower(), tumor_class.strip()
        )
        query["predicted_class"] = normalized_cls

    if search and search.strip():
        escaped = re.escape(search.strip())
        regex_filter = {"$regex": escaped, "$options": "i"}
        query["$or"] = [
            {"scan_id": regex_filter},
            {"scan_code": regex_filter},
            {"patient_label": regex_filter},
            {"doctor_name": regex_filter},
        ]

    cursor = db["scans"].find(query).sort("created_at", -1).limit(limit)
    docs = await cursor.to_list(length=limit)
    return [serialize_scan_doc(doc) for doc in docs]


@router.get("/scans/{scan_id}", response_model=ScanRecordResponse)
async def get_scan_detail(
    scan_id: str,
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
    storage: StorageService = Depends(get_storage_service),
) -> ScanRecordResponse:
    """Return full scan details and 4-stage preprocessing previews."""
    scan_doc = await _fetch_authorized_scan(scan_id, current_user, db)

    stages_data_urls: Optional[Dict[str, str]] = None
    try:
        raw_path = storage.resolve_upload_path(scan_doc["raw_image_url"])
        if raw_path.is_file():
            raw_bytes = await asyncio.to_thread(raw_path.read_bytes)
            stages = await asyncio.to_thread(preprocess_bytes_with_stages, raw_bytes)
            stages_data_urls = {
                "original": array_to_png_data_url(stages["original"]),
                "resized": array_to_png_data_url(stages["resized"]),
                "denoised": array_to_png_data_url(stages["denoised"]),
                "clahe": array_to_png_data_url(stages["clahe"]),
            }
    except Exception:
        stages_data_urls = None

    return serialize_scan_doc(scan_doc, stages_data_urls=stages_data_urls)


@router.post("/scans/{scan_id}/stress-test", response_model=StressTestResponse)
async def run_scan_stress_test(
    scan_id: str,
    payload: StressTestRequest,
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
    predictor: NeuroXAIPredictor = Depends(get_predictor),
    storage: StorageService = Depends(get_storage_service),
) -> StressTestResponse:
    """Apply controlled MRI artifacts to a saved scan and re-run live AI inference."""
    scan_doc = await _fetch_authorized_scan(scan_id, current_user, db)

    try:
        raw_path = storage.resolve_upload_path(scan_doc["raw_image_url"])
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if not raw_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored raw MRI image file not found on disk.",
        )

    try:
        degraded_result = await asyncio.to_thread(
            predictor.predict_stress_test,
            raw_path,
            payload.noise_level,
            payload.blur_level,
            payload.motion_level,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    clean_class = str(scan_doc["predicted_class"])
    clean_conf = float(scan_doc["confidence"])
    degraded_class = str(degraded_result["predicted_class"])
    degraded_conf = float(degraded_result["confidence"])

    stages = degraded_result["stages"]
    return StressTestResponse(
        scan_id=scan_id,
        clean_class=clean_class,
        clean_confidence=clean_conf,
        degraded_class=degraded_class,
        degraded_confidence=degraded_conf,
        confidence_delta=round(degraded_conf - clean_conf, 2),
        prediction_flipped=(degraded_class != clean_class),
        probabilities=degraded_result["probabilities"],
        inference_time_ms=degraded_result["inference_time_ms"],
        noise_level=payload.noise_level,
        blur_level=payload.blur_level,
        motion_level=payload.motion_level,
        gradcam_metrics=(
            GradcamMetrics(**degraded_result["gradcam_metrics"])
            if degraded_result.get("gradcam_metrics")
            else None
        ),
        degraded_clahe_data_url=array_to_png_data_url(stages["clahe"]),
        degraded_gradcam_data_url=array_to_png_data_url(stages["gradcam"]),
    )


@router.patch("/scans/{scan_id}/notes", response_model=ScanRecordResponse)
async def update_clinical_notes(
    scan_id: str,
    payload: ClinicalNotesUpdateRequest,
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> ScanRecordResponse:
    """Update radiologist clinical remarks for an authorized scan."""
    await _fetch_authorized_scan(scan_id, current_user, db)
    now = datetime.now(timezone.utc)
    cleaned_notes = payload.clinical_notes.strip()

    await db["scans"].update_one(
        {"scan_id": scan_id},
        {"$set": {"clinical_notes": cleaned_notes, "updated_at": now}},
    )
    updated_doc = await db["scans"].find_one({"scan_id": scan_id})
    if updated_doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scan not found.")
    invalidate_admin_cache()
    return serialize_scan_doc(updated_doc)


@router.patch("/scans/{scan_id}/annotations", response_model=ScanRecordResponse)
async def update_scan_annotations(
    scan_id: str,
    payload: ScanAnnotationsUpdateRequest,
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> ScanRecordResponse:
    """Persist clinician lesion caliper measurements / ROIs in MongoDB."""
    await _fetch_authorized_scan(scan_id, current_user, db)
    now = datetime.now(timezone.utc)
    serialized_annotations = [item.model_dump() for item in payload.annotations]

    await db["scans"].update_one(
        {"scan_id": scan_id},
        {"$set": {"lesion_annotations": serialized_annotations, "updated_at": now}},
    )
    updated_doc = await db["scans"].find_one({"scan_id": scan_id})
    if updated_doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scan not found.")
    invalidate_admin_cache()
    return serialize_scan_doc(updated_doc)


@router.patch("/scans/{scan_id}/peer-review", response_model=ScanRecordResponse)
async def update_scan_peer_review(
    scan_id: str,
    payload: PeerReviewUpdateRequest,
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> ScanRecordResponse:
    """Flag or resolve a scan for senior peer-review escalation."""
    await _fetch_authorized_scan(scan_id, current_user, db)
    now = datetime.now(timezone.utc)
    cleaned_note = payload.note.strip() if payload.note and payload.note.strip() else None

    await db["scans"].update_one(
        {"scan_id": scan_id},
        {
            "$set": {
                "peer_review_flagged": bool(payload.flagged),
                "peer_review_note": cleaned_note if payload.flagged else None,
                "updated_at": now,
            }
        },
    )
    updated_doc = await db["scans"].find_one({"scan_id": scan_id})
    if updated_doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scan not found.")
    invalidate_admin_cache()
    return serialize_scan_doc(updated_doc)


@router.get("/scans/{scan_id}/pdf")
async def download_scan_pdf_report(
    scan_id: str,
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
    storage: StorageService = Depends(get_storage_service),
) -> StreamingResponse:
    """Generate and stream a single-page ReportLab clinical PDF diagnostic report."""
    scan_doc = await _fetch_authorized_scan(scan_id, current_user, db)
    pdf_bytes = await asyncio.to_thread(
        generate_scan_report_pdf,
        scan_doc,
        storage.uploads_dir,
    )
    headers = {
        "Content-Disposition": f'attachment; filename="NeuroXAI_Report_{scan_id}.pdf"'
    }
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers=headers,
    )


def _build_anonymized_case_bundle_zip(
    scan_doc: Dict[str, Any],
    storage: StorageService,
) -> bytes:
    """Build an in-memory ZIP archive with scan PNGs and de-identified telemetry JSON."""
    scan_id = str(scan_doc["scan_id"])
    created_at = scan_doc.get("created_at")
    if isinstance(created_at, datetime):
        created_iso = created_at.astimezone(timezone.utc).isoformat()
    else:
        created_iso = str(created_at or datetime.now(timezone.utc).isoformat())

    anonymized_telemetry = {
        "scan_id": scan_id,
        "tesla_strength": str(scan_doc.get("tesla_strength") or "3.0T"),
        "predicted_class": str(scan_doc["predicted_class"]),
        "confidence": float(scan_doc["confidence"]),
        "probabilities": {
            str(k): float(v) for k, v in dict(scan_doc.get("probabilities") or {}).items()
        },
        "selected_features": int(scan_doc.get("selected_features") or 0),
        "total_features": int(scan_doc.get("total_features") or 512),
        "gradcam_metrics": scan_doc.get("gradcam_metrics"),
        "inference_time_ms": float(scan_doc.get("inference_time_ms") or 0.0),
        "created_at": created_iso,
        "anonymized": True,
    }

    image_entries = [
        ("raw_mri.png", str(scan_doc.get("raw_image_url") or "")),
        ("clahe_enhanced.png", str(scan_doc.get("clahe_image_url") or "")),
        ("gradcam_overlay.png", str(scan_doc.get("gradcam_image_url") or "")),
    ]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, upload_url in image_entries:
            if not upload_url:
                continue
            path = storage.resolve_upload_path(upload_url)
            if path.is_file():
                zf.writestr(arcname, path.read_bytes())

        zf.writestr(
            "telemetry.json",
            json.dumps(anonymized_telemetry, indent=2),
        )

    return buf.getvalue()


@router.get("/scans/{scan_id}/bundle")
async def download_anonymized_case_bundle(
    scan_id: str,
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
    storage: StorageService = Depends(get_storage_service),
) -> StreamingResponse:
    """Package raw MRI, CLAHE, Grad-CAM PNGs and anonymized telemetry JSON into a ZIP export."""
    scan_doc = await _fetch_authorized_scan(scan_id, current_user, db)
    zip_bytes = await asyncio.to_thread(
        _build_anonymized_case_bundle_zip,
        scan_doc,
        storage,
    )
    headers = {
        "Content-Disposition": f'attachment; filename="NeuroXAI_CaseBundle_{scan_id}.zip"'
    }
    return StreamingResponse(
        io.BytesIO(zip_bytes),
        media_type="application/zip",
        headers=headers,
    )


@router.delete("/scans/{scan_id}", response_model=AdminScanDeleteResponse)
async def delete_authorized_scan(
    scan_id: str,
    current_user: Dict[str, Any] = Depends(require_doctor_or_admin),
    db: AsyncIOMotorDatabase = Depends(get_database),
    storage: StorageService = Depends(get_storage_service),
) -> AdminScanDeleteResponse:
    """Delete an authorized scan (doctor own scan or admin) from MongoDB and local disk."""
    await _fetch_authorized_scan(scan_id, current_user, db)
    delete_res = await db["scans"].delete_one({"scan_id": scan_id})
    if delete_res.deleted_count == 0:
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
        action="scan.delete",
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
