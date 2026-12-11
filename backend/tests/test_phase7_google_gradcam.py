"""Phase 7 backend tests: Google OAuth ID token verification and Grad-CAM spatial telemetry."""

from __future__ import annotations

import io
import socket
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import pytest_asyncio
from fastapi import FastAPI
from mongomock_motor import AsyncMongoMockClient
from motor.motor_asyncio import AsyncIOMotorClient
from pypdf import PdfReader

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import app.routes.auth_routes as auth_routes_mod  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.database import DEFAULT_ADMIN_EMAIL, ensure_indexes, get_database, seed_default_admin  # noqa: E402
from app.ml.gradcam import compute_gradcam_metrics  # noqa: E402
from app.services.pdf_service import generate_scan_report_pdf  # noqa: E402


def _is_local_mongod_available(host: str = "127.0.0.1", port: int = 27017) -> bool:
    sock = socket.socket()
    sock.settimeout(0.8)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


@pytest_asyncio.fixture
async def google_auth_client(monkeypatch: pytest.MonkeyPatch):
    """Build an isolated FastAPI test app with Google OAuth route and test DB."""
    use_real = _is_local_mongod_available()
    if use_real:
        client: Any = AsyncIOMotorClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        db = client["neuroxai_test"]
        await client.drop_database("neuroxai_test")
    else:
        client = AsyncMongoMockClient()
        db = client["neuroxai_test"]

    await ensure_indexes(db)
    await seed_default_admin(db)

    app = FastAPI()
    app.include_router(auth_routes_mod.router)
    app.dependency_overrides[get_database] = lambda: db

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        yield http_client, db, monkeypatch

    get_settings.cache_clear()
    if use_real:
        await client.drop_database("neuroxai_test")
    client.close()


def test_gradcam_spatial_telemetry_quadrants_and_pdf() -> None:
    clahe = np.full((224, 224), 120, dtype=np.uint8)

    # Top-left hotspot -> Left Frontal / Anterior
    hm_tl = np.zeros((224, 224), dtype=np.float32)
    hm_tl[20:60, 20:60] = 0.92
    m_tl = compute_gradcam_metrics(hm_tl, clahe)
    assert m_tl["peak_activation"] == pytest.approx(0.92, abs=1e-3)
    assert m_tl["primary_quadrant"] == "Left Frontal / Anterior"
    assert m_tl["hotspot_coverage_pct"] > 0.0

    # Bottom-right hotspot -> Right Parieto-Occipital / Posterior
    hm_br = np.zeros((224, 224), dtype=np.float32)
    hm_br[160:200, 160:200] = 0.85
    m_br = compute_gradcam_metrics(hm_br, clahe)
    assert m_br["primary_quadrant"] == "Right Parieto-Occipital / Posterior"

    # Center hotspot -> Central / Sellar Midline
    hm_c = np.zeros((224, 224), dtype=np.float32)
    hm_c[96:128, 96:128] = 0.78
    m_c = compute_gradcam_metrics(hm_c, clahe)
    assert m_c["primary_quadrant"] == "Central / Sellar Midline"

    # PDF includes Explainable Localization Telemetry row on single page
    pdf_bytes = generate_scan_report_pdf(
        {
            "scan_id": "SCN-TELEM01",
            "patient_label": "PT-9901",
            "tesla_strength": "3.0T",
            "doctor_name": "Dr. Kavya Menon",
            "predicted_class": "Glioma",
            "confidence": 94.6,
            "selected_features": 182,
            "total_features": 512,
            "probabilities": {
                "Glioma": 0.946,
                "Meningioma": 0.031,
                "No-Tumor": 0.012,
                "Pituitary": 0.011,
            },
            "gradcam_metrics": m_tl,
        }
    )
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) == 1
    text = reader.pages[0].extract_text()
    assert "Explainable Localization Telemetry" in text
    assert "Left Frontal / Anterior" in text
    assert "0.920" in text


@pytest.mark.asyncio
async def test_google_oauth_verification_and_account_linking(google_auth_client) -> None:
    http_client, db, monkeypatch = google_auth_client

    # 1. Missing GOOGLE_CLIENT_ID -> 503
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "")
    get_settings.cache_clear()
    res_unconf = await http_client.post(
        "/api/auth/google",
        json={"credential": "dummy.google.id.token.payload"},
    )
    assert res_unconf.status_code == 503

    # Configure GOOGLE_CLIENT_ID
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-google-client-id.apps.googleusercontent.com")
    get_settings.cache_clear()

    # 2. Invalid/expired Google token -> 401
    def _reject_token(*args, **kwargs):
        raise ValueError("Invalid token signature")

    monkeypatch.setattr(auth_routes_mod.id_token, "verify_oauth2_token", _reject_token)
    res_invalid = await http_client.post(
        "/api/auth/google",
        json={"credential": "bad.google.id.token.value"},
    )
    assert res_invalid.status_code == 401

    # 2b. Audience mismatch -> 401 with actionable message
    def _reject_audience(*args, **kwargs):
        raise ValueError("Token has wrong audience: expected client_id")

    monkeypatch.setattr(auth_routes_mod.id_token, "verify_oauth2_token", _reject_audience)
    res_aud = await http_client.post(
        "/api/auth/google",
        json={"credential": "wrong.aud.google.id.token"},
    )
    assert res_aud.status_code == 401
    assert "audience mismatch" in res_aud.json()["detail"].lower()

    # 2c. Expired token -> 401 with safe reason code expired_token
    def _reject_expired(*args, **kwargs):
        raise ValueError("Token expired, 1700000000 < 1700000900")

    monkeypatch.setattr(auth_routes_mod.id_token, "verify_oauth2_token", _reject_expired)
    res_exp = await http_client.post(
        "/api/auth/google",
        json={"credential": "expired.google.id.token"},
    )
    assert res_exp.status_code == 401
    assert "expired_token" in res_exp.json()["detail"].lower()

    # 3. Unverified Google email -> 401
    monkeypatch.setattr(
        auth_routes_mod.id_token,
        "verify_oauth2_token",
        lambda token, req, aud, **kwargs: {
            "sub": "google-sub-000",
            "email": "unverified@hospital.org",
            "email_verified": False,
            "name": "Unverified User",
        },
    )
    res_unverified = await http_client.post(
        "/api/auth/google",
        json={"credential": "unverified.google.id.token"},
    )
    assert res_unverified.status_code == 401

    # 4. New Google user creates doctor account with auth_provider="google" (also testing id_token alias)
    monkeypatch.setattr(
        auth_routes_mod.id_token,
        "verify_oauth2_token",
        lambda token, req, aud, **kwargs: {
            "sub": "google-sub-12345",
            "email": "dr.rohan@neuroclinic.org",
            "email_verified": True,
            "name": "Dr. Rohan Kulkarni",
        },
    )
    res_new = await http_client.post(
        "/api/auth/google",
        json={"id_token": "valid.google.id.token.doctor"},
    )
    assert res_new.status_code == 200
    body_new = res_new.json()
    assert body_new["token_type"] == "bearer"
    assert body_new["user"]["role"] == "doctor"
    assert body_new["user"]["full_name"] == "Dr. Rohan Kulkarni"

    stored_doc = await db["users"].find_one({"email": "dr.rohan@neuroclinic.org"})
    assert stored_doc is not None
    assert stored_doc["auth_provider"] == "google"
    assert stored_doc["google_sub"] == "google-sub-12345"

    # 5. Existing admin logging in with Google preserves role="admin" & full_name, links google_sub
    monkeypatch.setattr(
        auth_routes_mod.id_token,
        "verify_oauth2_token",
        lambda token, req, aud, **kwargs: {
            "sub": "google-sub-admin-99",
            "email": DEFAULT_ADMIN_EMAIL,
            "email_verified": True,
            "name": "Different Google Display Name",
        },
    )
    res_admin = await http_client.post(
        "/api/auth/google",
        json={"credential": "valid.google.id.token.admin"},
    )
    assert res_admin.status_code == 200
    admin_body = res_admin.json()
    assert admin_body["user"]["role"] == "admin"
    assert admin_body["user"]["full_name"] == "System Administrator"

    stored_admin = await db["users"].find_one({"email": DEFAULT_ADMIN_EMAIL})
    assert stored_admin is not None
    assert stored_admin["google_sub"] == "google-sub-admin-99"

    # 6. Deactivated Google user -> 403 Forbidden
    await db["users"].update_one(
        {"email": "dr.rohan@neuroclinic.org"},
        {"$set": {"is_active": False}},
    )
    monkeypatch.setattr(
        auth_routes_mod.id_token,
        "verify_oauth2_token",
        lambda token, req, aud, **kwargs: {
            "sub": "google-sub-12345",
            "email": "dr.rohan@neuroclinic.org",
            "email_verified": True,
            "name": "Dr. Rohan Kulkarni",
        },
    )
    res_disabled = await http_client.post(
        "/api/auth/google",
        json={"credential": "valid.google.id.token.doctor"},
    )
    assert res_disabled.status_code == 403

    # 7. Mobile OAuth2 redirect flow via access_token (valid + audience mismatch rejection)
    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict[str, Any]:
            return self._payload

    def _mock_get_valid(url: str, **kwargs: Any) -> _FakeResp:
        if "tokeninfo" in url:
            return _FakeResp(
                200,
                {
                    "aud": "test-google-client-id.apps.googleusercontent.com",
                    "email": "dr.mobile@neuroclinic.org",
                    "email_verified": "true",
                    "sub": "google-sub-mobile-77",
                },
            )
        return _FakeResp(
            200,
            {
                "sub": "google-sub-mobile-77",
                "email": "dr.mobile@neuroclinic.org",
                "email_verified": True,
                "name": "Dr. Mobile Clinician",
            },
        )

    monkeypatch.setattr(auth_routes_mod.requests, "get", _mock_get_valid)
    res_access_ok = await http_client.post(
        "/api/auth/google",
        json={"access_token": "ya29.valid.mobile.oauth.access.token"},
    )
    assert res_access_ok.status_code == 200
    body_mobile = res_access_ok.json()
    assert body_mobile["user"]["email"] == "dr.mobile@neuroclinic.org"
    assert body_mobile["user"]["auth_provider"] == "google"
    assert body_mobile["user"]["role"] == "doctor"

    def _mock_get_bad_aud(url: str, **kwargs: Any) -> _FakeResp:
        return _FakeResp(
            200,
            {
                "aud": "wrong-client-id.apps.googleusercontent.com",
                "email": "dr.mobile@neuroclinic.org",
                "email_verified": "true",
            },
        )

    monkeypatch.setattr(auth_routes_mod.requests, "get", _mock_get_bad_aud)
    res_access_bad_aud = await http_client.post(
        "/api/auth/google",
        json={"access_token": "ya29.wrong.aud.access.token"},
    )
    assert res_access_bad_aud.status_code == 401
    assert "audience mismatch" in res_access_bad_aud.json()["detail"].lower()
