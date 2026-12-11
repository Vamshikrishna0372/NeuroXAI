"""End-to-end Phase 5 FastAPI integration tests covering diagnosis, RBAC, stress-test, PDF, /uploads, and admin governance."""

from __future__ import annotations

import io
import json
import pickle
import socket
import sys
from pathlib import Path
from typing import Any

import cv2
import httpx
import keras
import numpy as np
import pytest
import pytest_asyncio
from mongomock_motor import AsyncMongoMockClient
from motor.motor_asyncio import AsyncIOMotorClient
from pypdf import PdfReader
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
    DEFAULT_ADMIN_EMAIL,
    DEFAULT_ADMIN_PASSWORD,
    ensure_indexes,
    seed_default_admin,
    set_database,
)


def _is_local_mongod_available(host: str = "127.0.0.1", port: int = 27017) -> bool:
    sock = socket.socket()
    sock.settimeout(0.8)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def _make_mri_png_bytes(seed: int = 11) -> bytes:
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:160, :160]
    img = np.full((160, 160), 12, dtype=np.uint8)
    skull = ((yy - 80) ** 2 + (xx - 80) ** 2) <= 58**2
    lesion = ((yy - 58) ** 2 + (xx - 92) ** 2) <= 14**2
    img[skull] = 115
    img[lesion] = 226
    noise = rng.integers(-8, 9, size=(160, 160), endpoint=True)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _build_temp_artifacts(art_dir: Path) -> None:
    inputs = keras.Input(shape=(224, 224, 3), name="mri_input")
    x = keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(inputs)
    x = keras.layers.MaxPooling2D(4)(x)
    top_act = keras.layers.Conv2D(32, 3, padding="same", activation="relu", name="top_activation")(x)
    pooled = keras.layers.GlobalAveragePooling2D()(top_act)
    fusion = keras.layers.Dense(512, activation="relu", name="fusion_features")(pooled)
    outputs = keras.layers.Dense(4, activation="softmax", name="class_probabilities")(fusion)
    model = keras.Model(inputs=inputs, outputs=outputs, name="phase5_integration_hybrid")
    model.save(str(art_dir / "brain_hybrid_model.keras"))

    rng = np.random.default_rng(42)
    mask = np.zeros(512, dtype=bool)
    mask[:185] = True
    rng.shuffle(mask)
    np.save(str(art_dir / "gwo_mask.npy"), mask)

    x_train = rng.normal(0.0, 1.0, size=(40, int(mask.sum()))).astype(np.float32)
    y_train = np.tile(np.arange(4, dtype=np.int32), 10)
    for c in range(4):
        x_train[y_train == c, c * 10 : (c + 1) * 10] += 2.2

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, random_state=42)),
        ]
    )
    clf.fit(x_train, y_train)
    with (art_dir / "gwo_classifier.pkl").open("wb") as f:
        pickle.dump(clf, f, protocol=pickle.HIGHEST_PROTOCOL)

    benchmarks = {
        "model_name": "NeuroXAI Hybrid EfficientNet-B0 + ViT + Attention Fusion + GWO",
        "class_names": ["glioma", "meningioma", "notumor", "pituitary"],
        "gwo_optimization": {
            "total_features": 512,
            "selected_features": int(mask.sum()),
            "reduction_percent": round((1.0 - int(mask.sum()) / 512.0) * 100.0, 2),
        },
        "baseline_hybrid": {"test_accuracy": 0.94},
        "hybrid_gwo": {"test_accuracy": 0.96},
    }
    (art_dir / "benchmarks.json").write_text(json.dumps(benchmarks), encoding="utf-8")


@pytest_asyncio.fixture
async def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated FastAPI app + uploads + artifacts + test DB environment."""
    art_dir = tmp_path / "artifacts"
    uploads_dir = tmp_path / "uploads"
    art_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    _build_temp_artifacts(art_dir)

    monkeypatch.setenv("ARTIFACTS_DIR", str(art_dir))
    monkeypatch.setenv("UPLOADS_DIR", str(uploads_dir))
    monkeypatch.setenv("MONGODB_DB_NAME", "neuroxai_test")
    get_settings.cache_clear()
    predictor_mod._PREDICTOR_INSTANCE = None

    use_real_mongo = _is_local_mongod_available()
    if use_real_mongo:
        mongo_client: Any = AsyncIOMotorClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        test_db = mongo_client["neuroxai_test"]
        await mongo_client.drop_database("neuroxai_test")
    else:
        mongo_client = AsyncMongoMockClient()
        test_db = mongo_client["neuroxai_test"]

    await ensure_indexes(test_db)
    await seed_default_admin(test_db)
    set_database(test_db)

    # Load predictor explicitly for isolated temp artifacts
    predictor = predictor_mod.get_predictor()
    assert predictor.load(art_dir) is True

    app = app_main.create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield {
            "client": client,
            "db": test_db,
            "uploads_dir": uploads_dir,
            "artifacts_dir": art_dir,
        }

    predictor.unload()
    predictor_mod._PREDICTOR_INSTANCE = None
    set_database(None)
    get_settings.cache_clear()
    keras.backend.clear_session()
    if use_real_mongo:
        await mongo_client.drop_database("neuroxai_test")
    mongo_client.close()


@pytest.mark.asyncio
async def test_full_api_diagnosis_rbac_stress_pdf_and_admin(api_env) -> None:
    client: httpx.AsyncClient = api_env["client"]
    uploads_dir: Path = api_env["uploads_dir"]

    # 1. Health check, root status & Dual-Origin CORS preflight checks
    root_res = await client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["status"] == "ok"

    for test_origin in (
        "https://neuro-xai-five.vercel.app",
        "https://neuro-xai-git-main.vercel.app",
        "http://localhost:5173",
    ):
        preflight = await client.options(
            "/api/health",
            headers={
                "Origin": test_origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == test_origin

    health_res = await client.get("/api/health")
    assert health_res.status_code == 200
    health = health_res.json()
    assert health["status"] == "ok"
    assert health["model_status"] == "ready"
    assert "database" in health
    assert health["database_connected"] is True
    assert health["model_loaded"] is True
    assert health["selected_features"] == 185
    assert health["total_features"] == 512

    # 2. Register Doctor A & Doctor B
    reg_a = await client.post(
        "/api/auth/register",
        json={
            "full_name": "Dr. Arjun Verma",
            "email": "arjun.verma@neuroclinic.org",
            "password": "DoctorAPassword!2026",
            "specialization": "Neuroradiology",
        },
    )
    assert reg_a.status_code == 201
    token_a = reg_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    reg_b = await client.post(
        "/api/auth/register",
        json={
            "full_name": "Dr. Meera Iyer",
            "email": "meera.iyer@neuroclinic.org",
            "password": "DoctorBPassword!2026",
            "specialization": "Neurosurgery",
        },
    )
    assert reg_b.status_code == 201
    doc_b_id = reg_b.json()["user"]["id"]
    token_b = reg_b.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # 3. Doctor A uploads an MRI via POST /api/analyze
    mri_bytes = _make_mri_png_bytes()
    analyze_res = await client.post(
        "/api/analyze",
        headers=headers_a,
        files={"file": ("patient_axial_t1.png", mri_bytes, "image/png")},
        data={
            "scan_code": "MRI-AX-9001",
            "patient_label": "CASE-4410",
            "tesla_strength": "3.0T",
            "clinical_notes": "Initial axial T1 post-contrast scan.",
        },
    )
    assert analyze_res.status_code == 201
    scan = analyze_res.json()
    scan_id = scan["scan_id"]
    assert scan_id.startswith("SCN-")
    assert scan["scan_code"] == "MRI-AX-9001"
    assert scan["patient_label"] == "CASE-4410"
    assert scan["tesla_strength"] == "3.0T"
    assert scan["predicted_class"] in {"Glioma", "Meningioma", "No-Tumor", "Pituitary"}
    assert 0.0 <= scan["confidence"] <= 100.0
    assert scan["selected_features"] == 185
    assert scan["total_features"] == 512
    assert scan["gradcam_metrics"] is not None
    assert 0.0 <= scan["gradcam_metrics"]["peak_activation"] <= 1.0
    assert 0.0 <= scan["gradcam_metrics"]["hotspot_coverage_pct"] <= 100.0
    assert set(scan["stages_data_urls"].keys()) == {"original", "resized", "denoised", "clahe", "gradcam"}

    # Verify PNG files exist on disk and are served statically at /uploads/...
    for url_key in ("raw_image_url", "clahe_image_url", "gradcam_image_url"):
        rel_url = scan[url_key]
        assert rel_url.startswith("/uploads/")
        disk_path = uploads_dir / rel_url.removeprefix("/uploads/")
        assert disk_path.is_file()
        static_res = await client.get(rel_url)
        assert static_res.status_code == 200
        assert static_res.headers["content-type"].startswith("image/png")

    # 4. Doctor A sees own scan; Doctor B has strict 0-scan isolation & 403 on all scan routes
    hist_a = await client.get("/api/history", headers=headers_a)
    assert hist_a.status_code == 200
    assert len(hist_a.json()) == 1
    assert hist_a.json()[0]["scan_id"] == scan_id

    hist_b = await client.get("/api/history", headers=headers_b)
    assert hist_b.status_code == 200
    assert hist_b.json() == []

    assert (await client.get(f"/api/scans/{scan_id}", headers=headers_b)).status_code == 403
    assert (
        await client.post(
            f"/api/scans/{scan_id}/stress-test",
            headers=headers_b,
            json={"noise_level": 0.3, "blur_level": 0.2, "motion_level": 0.4},
        )
    ).status_code == 403
    assert (
        await client.patch(
            f"/api/scans/{scan_id}/notes",
            headers=headers_b,
            json={"clinical_notes": "Unauthorized edit attempt"},
        )
    ).status_code == 403
    assert (
        await client.patch(
            f"/api/scans/{scan_id}/peer-review",
            headers=headers_b,
            json={"flagged": True, "note": "Unauthorized escalation"},
        )
    ).status_code == 403
    assert (await client.get(f"/api/scans/{scan_id}/pdf", headers=headers_b)).status_code == 403

    # 5. Doctor A updates notes, runs stress-test, and checks scan detail
    notes_res = await client.patch(
        f"/api/scans/{scan_id}/notes",
        headers=headers_a,
        json={"clinical_notes": "Confirmed hyperintense parietal lesion; neurosurgery consult."},
    )
    assert notes_res.status_code == 200
    assert "parietal lesion" in notes_res.json()["clinical_notes"]

    detail_res = await client.get(f"/api/scans/{scan_id}", headers=headers_a)
    assert detail_res.status_code == 200
    assert set(detail_res.json()["stages_data_urls"].keys()) == {
        "original",
        "resized",
        "denoised",
        "clahe",
    }

    stress_res = await client.post(
        f"/api/scans/{scan_id}/stress-test",
        headers=headers_a,
        json={"noise_level": 0.45, "blur_level": 0.35, "motion_level": 0.5},
    )
    assert stress_res.status_code == 200
    stress = stress_res.json()
    assert stress["scan_id"] == scan_id
    assert stress["clean_class"] == scan["predicted_class"]
    assert isinstance(stress["confidence_delta"], float)
    assert stress["gradcam_metrics"] is not None
    assert "primary_quadrant" in stress["gradcam_metrics"]
    assert stress["degraded_gradcam_data_url"].startswith("data:image/png;base64,")

    # 6. Admin logs in, sees all scans & overview, downloads Doctor A's PDF, toggles Doctor B
    admin_login = await client.post(
        "/api/auth/login",
        json={"email": DEFAULT_ADMIN_EMAIL, "password": DEFAULT_ADMIN_PASSWORD},
    )
    assert admin_login.status_code == 200
    admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

    # Doctor cannot hit admin endpoints
    assert (await client.get("/api/admin/overview", headers=headers_a)).status_code == 403
    assert (await client.get("/api/admin/users", headers=headers_a)).status_code == 403
    assert (await client.get("/api/admin/artifacts", headers=headers_a)).status_code == 403
    assert (await client.post("/api/admin/artifacts/reload", headers=headers_a)).status_code == 403
    assert (
        await client.patch(
            f"/api/admin/users/{doc_b_id}/role",
            headers=headers_a,
            json={"role": "admin"},
        )
    ).status_code == 403
    assert (await client.delete(f"/api/admin/scans/{scan_id}", headers=headers_a)).status_code == 403

    admin_hist = await client.get("/api/history", headers=admin_headers)
    assert admin_hist.status_code == 200
    assert len(admin_hist.json()) == 1
    assert admin_hist.json()[0]["doctor_email"] == "arjun.verma@neuroclinic.org"

    overview_res = await client.get("/api/admin/overview", headers=admin_headers)
    assert overview_res.status_code == 200
    overview = overview_res.json()
    assert overview["total_scans"] == 1
    assert overview["total_users"] == 3
    assert overview["active_doctors"] == 2
    assert overview["model_loaded"] is True

    users_res = await client.get("/api/admin/users", headers=admin_headers)
    assert users_res.status_code == 200
    assert len(users_res.json()) == 3

    pdf_res = await client.get(f"/api/scans/{scan_id}/pdf", headers=admin_headers)
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-")
    reader = PdfReader(io.BytesIO(pdf_res.content))
    assert len(reader.pages) == 1

    toggle_res = await client.patch(f"/api/admin/users/{doc_b_id}/toggle", headers=admin_headers)
    assert toggle_res.status_code == 200
    assert toggle_res.json()["is_active"] is False

    # Doctor B is now blocked with 403
    assert (await client.get("/api/history", headers=headers_b)).status_code == 403

    # Benchmarks endpoint returns exported benchmarks.json
    bench_res = await client.get("/api/benchmarks", headers=headers_a)
    assert bench_res.status_code == 200
    assert bench_res.json()["benchmarks_available"] is True
    assert bench_res.json()["gwo_optimization"]["selected_features"] == 185

    # Peer-review escalation flagging & flagged_only filter
    flag_res = await client.patch(
        f"/api/scans/{scan_id}/peer-review",
        headers=headers_a,
        json={"flagged": True, "note": "Borderline tumor margin — escalate for senior review"},
    )
    assert flag_res.status_code == 200
    assert flag_res.json()["peer_review_flagged"] is True
    assert "senior review" in flag_res.json()["peer_review_note"]

    flagged_hist = await client.get("/api/history?flagged_only=true", headers=headers_a)
    assert flagged_hist.status_code == 200
    assert len(flagged_hist.json()) == 1

    unflag_res = await client.patch(
        f"/api/scans/{scan_id}/peer-review",
        headers=admin_headers,
        json={"flagged": False},
    )
    assert unflag_res.status_code == 200
    assert unflag_res.json()["peer_review_flagged"] is False
    assert (await client.get("/api/history?flagged_only=true", headers=admin_headers)).json() == []

    # 7. Admin Artifacts Telemetry, Role Promote/Demote, Self-Protection & Scan Deletion (DB + Disk)
    art_res = await client.get("/api/admin/artifacts", headers=admin_headers)
    assert art_res.status_code == 200
    art_data = art_res.json()
    assert art_data["model_loaded"] is True
    assert len(art_data["files"]) == 4
    assert all(f["exists"] for f in art_data["files"])

    reload_res = await client.post("/api/admin/artifacts/reload", headers=admin_headers)
    assert reload_res.status_code == 200
    assert reload_res.json()["model_loaded"] is True

    promote_res = await client.patch(
        f"/api/admin/users/{doc_b_id}/role",
        headers=admin_headers,
        json={"role": "admin"},
    )
    assert promote_res.status_code == 200
    assert promote_res.json()["role"] == "admin"

    demote_res = await client.patch(
        f"/api/admin/users/{doc_b_id}/role",
        headers=admin_headers,
        json={"role": "doctor"},
    )
    assert demote_res.status_code == 200
    assert demote_res.json()["role"] == "doctor"

    admin_me_id = admin_login.json()["user"]["id"]
    self_demote_res = await client.patch(
        f"/api/admin/users/{admin_me_id}/role",
        headers=admin_headers,
        json={"role": "doctor"},
    )
    assert self_demote_res.status_code == 400

    del_res = await client.delete(f"/api/admin/scans/{scan_id}", headers=admin_headers)
    assert del_res.status_code == 200
    assert del_res.json()["deleted_files"] == 3
    assert (await client.get(f"/api/scans/{scan_id}", headers=admin_headers)).status_code == 404
    for bucket in ("raw", "clahe", "gradcam"):
        assert not (uploads_dir / bucket / f"{scan_id}.png").exists()

    # 8. POST /api/predict alias & Doctor own-scan DELETE /api/scans/{scan_id} with RBAC isolation
    pred_res = await client.post(
        "/api/predict",
        headers=headers_a,
        files={"file": ("patient_axial_predict.png", mri_bytes, "image/png")},
        data={"scan_code": "MRI-PRED-01", "patient_label": "CASE-PRED"},
    )
    assert pred_res.status_code == 201
    pred_scan_id = pred_res.json()["scan_id"]

    # Doctor B cannot delete Doctor A's scan -> 403
    del_forbidden = await client.delete(f"/api/scans/{pred_scan_id}", headers=headers_b)
    assert del_forbidden.status_code == 403

    # Doctor A deletes own scan -> 200 & removed from MongoDB + disk
    del_own = await client.delete(f"/api/scans/{pred_scan_id}", headers=headers_a)
    assert del_own.status_code == 200
    assert del_own.json()["deleted_files"] == 3
    assert (await client.get(f"/api/scans/{pred_scan_id}", headers=headers_a)).status_code == 404
    for bucket in ("raw", "clahe", "gradcam"):
        assert not (uploads_dir / bucket / f"{pred_scan_id}.png").exists()
