"""Phase 15 tests: profile self-management, password change, and anonymized ZIP case bundle export."""

from __future__ import annotations

import io
import json
import pickle
import socket
import sys
import zipfile
from pathlib import Path
from typing import Any

import cv2
import httpx
import keras
import numpy as np
import pytest
import pytest_asyncio
from mongomock_motor import AsyncMongoMockClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import app.main as app_main  # noqa: E402
import app.ml.predictor as predictor_mod  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.database import (  # noqa: E402
    close_mongo_connection,
    connect_to_mongo,
    ensure_indexes,
    seed_default_admin,
    set_database,
)
from app.services.cache_service import invalidate_all_caches  # noqa: E402


def _is_local_mongod_available(host: str = "127.0.0.1", port: int = 27017) -> bool:
    sock = socket.socket()
    sock.settimeout(0.6)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def _make_mri_png_bytes(seed: int = 33) -> bytes:
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:160, :160]
    img = np.full((160, 160), 12, dtype=np.uint8)
    skull = ((yy - 80) ** 2 + (xx - 80) ** 2) <= 56**2
    lesion = ((yy - 62) ** 2 + (xx - 94) ** 2) <= 13**2
    img[skull] = 114
    img[lesion] = 226
    noise = rng.integers(-6, 7, size=(160, 160), endpoint=True)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _build_temp_artifacts(art_dir: Path) -> None:
    inputs = keras.Input(shape=(224, 224, 3), name="mri_input")
    x = keras.layers.Conv2D(12, 3, strides=2, padding="same", activation="relu")(inputs)
    x = keras.layers.MaxPooling2D(4)(x)
    top_act = keras.layers.Conv2D(24, 3, padding="same", activation="relu", name="top_activation")(x)
    pooled = keras.layers.GlobalAveragePooling2D()(top_act)
    fusion = keras.layers.Dense(512, activation="relu", name="fusion_features")(pooled)
    outputs = keras.layers.Dense(4, activation="softmax", name="class_probabilities")(fusion)
    model = keras.Model(inputs=inputs, outputs=outputs, name="phase15_bundle_hybrid")
    model.save(str(art_dir / "brain_hybrid_model.keras"))

    rng = np.random.default_rng(42)
    mask = np.zeros(512, dtype=bool)
    mask[:182] = True
    rng.shuffle(mask)
    np.save(str(art_dir / "gwo_mask.npy"), mask)

    x_train = rng.normal(0.0, 1.0, size=(32, int(mask.sum()))).astype(np.float32)
    y_train = np.tile(np.arange(4, dtype=np.int32), 8)
    for c in range(4):
        x_train[y_train == c, c * 8 : (c + 1) * 8] += 2.0

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, random_state=42)),
        ]
    )
    clf.fit(x_train, y_train)
    with (art_dir / "gwo_classifier.pkl").open("wb") as f:
        pickle.dump(clf, f)


@pytest_asyncio.fixture
async def phase15_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    art_dir = tmp_path / "artifacts"
    uploads_dir = tmp_path / "uploads"
    art_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    _build_temp_artifacts(art_dir)

    monkeypatch.setenv("ARTIFACTS_DIR", str(art_dir))
    monkeypatch.setenv("UPLOADS_DIR", str(uploads_dir))
    get_settings.cache_clear()
    invalidate_all_caches()
    predictor_mod._predictor = None

    use_real = _is_local_mongod_available()
    if use_real:
        db = await connect_to_mongo("mongodb://127.0.0.1:27017", "neuroxai_phase15_test")
        await db.client.drop_database("neuroxai_phase15_test")
        await ensure_indexes(db)
        await seed_default_admin(db)
    else:
        mock_client: Any = AsyncMongoMockClient()
        db = mock_client["neuroxai_phase15_test"]
        await ensure_indexes(db)
        await seed_default_admin(db)
        set_database(db)

    app = app_main.create_app()
    predictor = predictor_mod.get_predictor()
    assert predictor.load(art_dir) is True

    async def fake_connect(*args, **kwargs):
        return db

    async def fake_close():
        return None

    monkeypatch.setattr(app_main, "connect_to_mongo", fake_connect)
    monkeypatch.setattr(app_main, "close_mongo_connection", fake_close)

    yield app, db

    invalidate_all_caches()
    set_database(None)
    await close_mongo_connection()
    predictor_mod._predictor = None
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_profile_password_and_anonymized_case_bundle(phase15_env):
    app, db = phase15_env

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # Register Doctor A
        reg_a = await client.post(
            "/api/auth/register",
            json={
                "full_name": "Dr. Priya Nair",
                "email": "priya.nair@neuroxai.local",
                "password": "InitialPass123!",
                "specialization": "Neuroradiology",
            },
        )
        assert reg_a.status_code == 201
        token_a = reg_a.json()["access_token"]
        headers_a = {"Authorization": f"Bearer {token_a}"}

        # 1. Update profile via PATCH /api/auth/profile
        prof_res = await client.patch(
            "/api/auth/profile",
            headers=headers_a,
            json={
                "full_name": "Dr. Priya Nair, MD",
                "specialization": "Neuro-Oncology Imaging",
            },
        )
        assert prof_res.status_code == 200
        assert prof_res.json()["full_name"] == "Dr. Priya Nair, MD"
        assert prof_res.json()["specialization"] == "Neuro-Oncology Imaging"

        # 2. Password change rejection on wrong current password
        bad_pw = await client.patch(
            "/api/auth/password",
            headers=headers_a,
            json={
                "current_password": "WrongPassword99",
                "new_password": "UpdatedPass456!",
            },
        )
        assert bad_pw.status_code == 400

        # 3. Password change succeeds & persists hashed_password
        ok_pw = await client.patch(
            "/api/auth/password",
            headers=headers_a,
            json={
                "current_password": "InitialPass123!",
                "new_password": "UpdatedPass456!",
            },
        )
        assert ok_pw.status_code == 200
        assert ok_pw.json()["message"] == "Password updated successfully"

        relogin = await client.post(
            "/api/auth/login",
            json={"email": "priya.nair@neuroxai.local", "password": "UpdatedPass456!"},
        )
        assert relogin.status_code == 200

        # 4. Upload MRI scan with patient_label & doctor attribution
        png_bytes = _make_mri_png_bytes()
        analyze_res = await client.post(
            "/api/analyze",
            headers=headers_a,
            files={"file": ("bundle_mri.png", png_bytes, "image/png")},
            data={
                "scan_code": "SENSITIVE-SCAN-CODE",
                "patient_label": "JOHN DOE DOB-1980",
                "tesla_strength": "3.0T",
            },
        )
        assert analyze_res.status_code == 201
        scan_id = analyze_res.json()["scan_id"]

        # 5. Export anonymized ZIP bundle and inspect contents
        bundle_res = await client.get(f"/api/scans/{scan_id}/bundle", headers=headers_a)
        assert bundle_res.status_code == 200
        assert bundle_res.headers["content-type"].startswith("application/zip")
        assert f"NeuroXAI_CaseBundle_{scan_id}.zip" in bundle_res.headers.get(
            "content-disposition", ""
        )

        with zipfile.ZipFile(io.BytesIO(bundle_res.content), "r") as zf:
            names = set(zf.namelist())
            assert {"raw_mri.png", "clahe_enhanced.png", "gradcam_overlay.png", "telemetry.json"}.issubset(
                names
            )
            telemetry = json.loads(zf.read("telemetry.json").decode("utf-8"))
            assert telemetry["scan_id"] == scan_id
            assert telemetry["anonymized"] is True
            assert "patient_label" not in telemetry
            assert "doctor_name" not in telemetry
            assert "doctor_email" not in telemetry
            assert "user_id" not in telemetry
            assert "JOHN DOE" not in json.dumps(telemetry)
            assert "priya.nair" not in json.dumps(telemetry)

        # 6. Register Doctor B and verify 403 isolation on Doctor A's bundle
        reg_b = await client.post(
            "/api/auth/register",
            json={
                "full_name": "Dr. Vikram Patel",
                "email": "vikram@neuroxai.local",
                "password": "DoctorBPass123!",
                "specialization": "Radiology",
            },
        )
        assert reg_b.status_code == 201
        headers_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}
        forbidden_bundle = await client.get(
            f"/api/scans/{scan_id}/bundle", headers=headers_b
        )
        assert forbidden_bundle.status_code == 403

        # 7. Google-only account without hashed_password gets 400 cleanly on PATCH /password
        await db["users"].insert_one(
            {
                "full_name": "Google Clinician",
                "email": "google.only@neuroxai.local",
                "hashed_password": "",
                "role": "doctor",
                "specialization": "Neuroradiology",
                "is_active": True,
            }
        )
        from app.security import create_access_token

        g_doc = await db["users"].find_one({"email": "google.only@neuroxai.local"})
        assert g_doc is not None
        g_token = create_access_token(str(g_doc["_id"]), str(g_doc["email"]), "doctor")
        g_pw_res = await client.patch(
            "/api/auth/password",
            headers={"Authorization": f"Bearer {g_token}"},
            json={"current_password": "anything", "new_password": "NewPassword123!"},
        )
        assert g_pw_res.status_code == 400
