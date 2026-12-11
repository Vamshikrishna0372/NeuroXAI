"""Strongly-typed Pydantic v2 schemas for Auth, Scans, Stress-Testing, and Admin APIs."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated, Dict, List, Literal, Optional

from email_validator import EmailNotValidError, validate_email
from pydantic import AfterValidator, BaseModel, Field, model_validator

_LOCAL_EMAIL_PATTERN = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
)


def _validate_email_address(value: str) -> str:
    """Validate email syntax while allowing internal .local clinical domains."""
    cleaned = value.strip().lower()
    if not cleaned:
        raise ValueError("Email address cannot be empty.")
    if cleaned.endswith(".local") or ".local@" in cleaned:
        if not _LOCAL_EMAIL_PATTERN.fullmatch(cleaned):
            raise ValueError("Invalid email address format.")
        return cleaned
    try:
        info = validate_email(cleaned, check_deliverability=False)
        return info.normalized.lower()
    except EmailNotValidError as exc:
        raise ValueError(str(exc)) from exc


ValidatedEmail = Annotated[str, AfterValidator(_validate_email_address)]


# ---------------------------------------------------------------------------
# Authentication & User Schemas
# ---------------------------------------------------------------------------
class UserRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: ValidatedEmail
    password: str = Field(..., min_length=8, max_length=128)
    specialization: str = Field(default="Neuroradiology", min_length=2, max_length=120)


class UserLoginRequest(BaseModel):
    email: ValidatedEmail
    password: str = Field(..., min_length=1, max_length=128)


class ProfileUpdateRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    specialization: Optional[str] = Field(default=None, min_length=2, max_length=120)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


class PasswordChangeResponse(BaseModel):
    message: str


class GoogleAuthRequest(BaseModel):
    credential: Optional[str] = Field(default=None, min_length=10)
    id_token: Optional[str] = Field(default=None, min_length=10)
    access_token: Optional[str] = Field(default=None, min_length=10)

    @model_validator(mode="after")
    def _normalize_google_credential(self) -> "GoogleAuthRequest":
        token_value = (self.credential or self.id_token or "").strip()
        access_value = (self.access_token or "").strip()
        if len(token_value) < 10 and len(access_value) < 10:
            raise ValueError("Missing valid Google ID credential, id_token, or access_token.")
        self.credential = token_value or None
        self.access_token = access_value or None
        return self


class GradcamMetrics(BaseModel):
    peak_activation: float
    hotspot_coverage_pct: float
    primary_quadrant: str


class UserResponse(BaseModel):
    id: str
    full_name: str
    email: ValidatedEmail
    role: Literal["doctor", "admin"]
    specialization: str
    auth_provider: str = "local"
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


# ---------------------------------------------------------------------------
# Scan Diagnosis & Artifact Stress-Testing Schemas
# ---------------------------------------------------------------------------
class LesionAnnotation(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    x1_norm: float = Field(..., ge=0.0, le=1.0)
    y1_norm: float = Field(..., ge=0.0, le=1.0)
    x2_norm: float = Field(..., ge=0.0, le=1.0)
    y2_norm: float = Field(..., ge=0.0, le=1.0)
    length_px: float = Field(..., ge=0.0)
    length_mm: Optional[float] = Field(default=None, ge=0.0)
    label: str = Field(default="Lesion Span", max_length=120)


class ScanAnnotationsUpdateRequest(BaseModel):
    annotations: List[LesionAnnotation] = Field(default_factory=list, max_length=20)


class ScanRecordResponse(BaseModel):
    id: str
    scan_id: str
    scan_code: str
    user_id: str
    doctor_name: str
    doctor_email: ValidatedEmail
    patient_label: str
    tesla_strength: str
    original_filename: str
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    selected_features: int
    total_features: int
    inference_time_ms: float
    raw_image_url: str
    clahe_image_url: str
    gradcam_image_url: str
    gradcam_metrics: Optional[GradcamMetrics] = None
    stages_data_urls: Optional[Dict[str, str]] = None
    clinical_notes: str = ""
    lesion_annotations: List[LesionAnnotation] = Field(default_factory=list)
    peer_review_flagged: bool = False
    peer_review_note: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None


class StressTestRequest(BaseModel):
    noise_level: float = Field(default=0.0, ge=0.0, le=1.0)
    blur_level: float = Field(default=0.0, ge=0.0, le=1.0)
    motion_level: float = Field(default=0.0, ge=0.0, le=1.0)


class StressTestResponse(BaseModel):
    scan_id: str
    clean_class: str
    clean_confidence: float
    degraded_class: str
    degraded_confidence: float
    confidence_delta: float
    prediction_flipped: bool
    probabilities: Dict[str, float]
    inference_time_ms: float
    noise_level: float
    blur_level: float
    motion_level: float
    gradcam_metrics: Optional[GradcamMetrics] = None
    degraded_clahe_data_url: Optional[str] = None
    degraded_gradcam_data_url: str


class ClinicalNotesUpdateRequest(BaseModel):
    clinical_notes: str = Field(..., max_length=5000)


class PeerReviewUpdateRequest(BaseModel):
    flagged: bool
    note: Optional[str] = Field(default=None, max_length=1000)


# ---------------------------------------------------------------------------
# Admin Governance & Overview Schemas
# ---------------------------------------------------------------------------
class AdminOverviewResponse(BaseModel):
    total_scans: int
    total_users: int
    active_users: int
    active_doctors: int
    class_distribution: Dict[str, int]
    average_confidence: float
    model_loaded: bool
    selected_features: int
    total_features: int
    recent_scans: List[ScanRecordResponse] = Field(default_factory=list)


class AdminUserItemResponse(BaseModel):
    id: str
    full_name: str
    email: ValidatedEmail
    role: Literal["doctor", "admin"]
    specialization: str
    auth_provider: str = "local"
    is_active: bool
    scan_count: int
    created_at: datetime


class UserStatusToggleResponse(BaseModel):
    id: str
    email: ValidatedEmail
    role: Literal["doctor", "admin"]
    is_active: bool
    message: str


class UserRoleUpdateRequest(BaseModel):
    role: Literal["doctor", "admin"]


class UserRoleUpdateResponse(BaseModel):
    id: str
    email: ValidatedEmail
    role: Literal["doctor", "admin"]
    message: str


class AdminScanDeleteResponse(BaseModel):
    scan_id: str
    deleted_files: int
    message: str


class ArtifactFileStatus(BaseModel):
    filename: str
    exists: bool
    size_bytes: int


class AdminArtifactsStatusResponse(BaseModel):
    model_loaded: bool
    selected_features: int
    total_features: int
    artifacts_dir: str
    load_error: Optional[str] = None
    files: List[ArtifactFileStatus] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    model_status: str = "pending"
    model_ready: bool = False
    database: str = "in_memory"
    database_connected: bool
    db_ping_ms: Optional[float] = None
    storage_mode: str = "in_memory"
    model_loaded: bool
    selected_features: int
    total_features: int
    load_error: Optional[str] = None
