"""Phase 14 tests: MongoDB pooling, live ping, compound indexes, TTL cache, GZip, /uploads cache headers, and sub-50ms warm latency."""

from __future__ import annotations

import os
import pickle
import socket
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import keras
import numpy as np
import pytest
import pytest_asyncio
from dotenv import dotenv_values
from mongomock_motor import AsyncMongoMockClient
from motor.motor_asyncio import AsyncIOMotorClient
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
    close_mongo_connection,
    connect_to_mongo,
    ensure_indexes,
    measure_db_ping_ms,
    seed_default_admin,
    set_database,
)
from app.services.cache_service import (  # noqa: E402
    TTLCache,
    admin_cache,
    invalidate_all_caches,
)


def _is_local_mongod_available(host: str = "127.0.0.1", port: int = 27017) -> bool:
    sock = socket.socket()
    sock.settimeout(0.6)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def _load_configured_env_mongo_url() -> str:
    env_path = BACKEND_ROOT / ".env"
    if not env_path.is_file():
        return os.environ.get("MONGODB_URL", "").strip()
    vals = dotenv_values(env_path)
    return str(vals.get("MONGODB_URL") or os.environ.get("MONGODB_URL") or "").strip()


def _make_mri_png_bytes(seed: int = 21) -> bytes:
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:160, :160]
    img = np.full((160, 160), 14, dtype=np.uint8)
    skull = ((yy - 80) ** 2 + (xx - 80) ** 2) <= 56**2
    lesion = ((yy - 60) ** 2 + (xx - 92) ** 2) <= 13**2
    img[skull] = 112
    img[lesion] = 228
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
    model = keras.Model(inputs=inputs, outputs=outputs, name="phase14_perf_hybrid")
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

    # Substantial benchmarks payload (> 1 KB) so GZipMiddleware triggers clearly
    (art_dir / "benchmarks.json").write_text(
        '{"dataset": {"train_total": 5200, "padding": "' + ("neuroxai-" * 120) + '"}, "gwo_optimization": {"selected_features": 182, "total_features": 512}}',
        encoding="utf-8",
    )


@pytest_asyncio.fixture
async def perf_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
        db = await connect_to_mongo("mongodb://127.0.0.1:27017", "neuroxai_phase14_test")
        await db.client.drop_database("neuroxai_phase14_test")
        await ensure_indexes(db)
        await seed_default_admin(db)
    else:
        mock_client: Any = AsyncMongoMockClient()
        db = mock_client["neuroxai_phase14_test"]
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
async def test_ttl_cache_expiration_and_invalidation():
    cache = TTLCache(default_ttl_seconds=0.12, max_entries=4)
    cache.set("alpha", {"ok": True})
    assert cache.get("alpha") == {"ok": True}
    time.sleep(0.16)
    assert cache.get("alpha") is None

    cache.set("prefix_1", 1, ttl_seconds=10.0)
    cache.set("prefix_2", 2, ttl_seconds=10.0)
    cache.set("other", 3, ttl_seconds=10.0)
    removed = cache.invalidate_prefix("prefix_")
    assert removed == 2
    assert cache.get("other") == 3


@pytest.mark.asyncio
async def test_configured_live_mongodb_if_present():
    """Verify live MongoDB Atlas / local URL from backend/.env when configured (never logs credentials)."""
    url = _load_configured_env_mongo_url()
    if not url:
        pytest.skip("No MONGODB_URL configured in backend/.env; live Atlas ping skipped cleanly.")

    client = AsyncIOMotorClient(
        url,
        maxPoolSize=30,
        minPoolSize=2,
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000,
    )
    try:
        t0 = time.perf_counter()
        res = await client.admin.command("ping")
        ping_ms = (time.perf_counter() - t0) * 1000.0
        assert float(res.get("ok", 0)) == 1.0
        assert ping_ms < 5000.0
    finally:
        client.close()


@pytest.mark.asyncio
async def test_compound_indexes_gzip_cache_headers_and_sub50ms_latency(perf_env):
    app, db = perf_env

    # 1. Verify required 3-collection indexes exist (users, scans, audit_logs)
    collections = set(await db.list_collection_names())
    assert collections.issubset({"users", "scans", "audit_logs"})

    user_indexes = await db["users"].index_information()
    scan_indexes = await db["scans"].index_information()
    audit_indexes = await db["audit_logs"].index_information()

    assert "idx_users_email_unique" in user_indexes
    assert "idx_users_role_active" in user_indexes
    assert "idx_users_created_desc" in user_indexes

    assert "idx_scans_scan_id_unique" in scan_indexes
    assert "idx_scans_user_created" in scan_indexes
    assert "idx_scans_user_class_created" in scan_indexes
    assert "idx_scans_user_flagged_created" in scan_indexes
    assert "idx_scans_class_created" in scan_indexes

    assert "idx_audit_logs_created_desc" in audit_indexes

    # Direct ping helper test
    connected, ping_ms, storage_mode = await measure_db_ping_ms(db)
    assert connected is True
    assert ping_ms is not None and ping_ms >= 0.0
    assert storage_mode in {"mongodb_atlas", "local_mongo", "in_memory"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # 2. Health endpoint telemetry
        health_res = await client.get("/api/health")
        assert health_res.status_code == 200
        health_json = health_res.json()
        assert health_json["database_connected"] is True
        assert health_json["model_ready"] is True
        assert health_json["model_loaded"] is True
        assert health_json["db_ping_ms"] is not None
        assert health_json["storage_mode"] in {"mongodb_atlas", "local_mongo", "in_memory"}

        # 3. Admin login & scan upload
        login_res = await client.post(
            "/api/auth/login",
            json={"email": DEFAULT_ADMIN_EMAIL, "password": DEFAULT_ADMIN_PASSWORD},
        )
        assert login_res.status_code == 200
        headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

        png_bytes = _make_mri_png_bytes()
        analyze_res = await client.post(
            "/api/analyze",
            headers=headers,
            files={"file": ("perf_mri.png", png_bytes, "image/png")},
            data={"scan_code": "PERF-001", "patient_label": "PT-PERF"},
        )
        assert analyze_res.status_code == 201
        scan_payload = analyze_res.json()
        scan_id = scan_payload["scan_id"]

        # 4. Static /uploads immutable Cache-Control header
        upload_res = await client.get(scan_payload["clahe_image_url"])
        assert upload_res.status_code == 200
        assert "max-age=31536000" in upload_res.headers.get("cache-control", "")
        assert "immutable" in upload_res.headers.get("cache-control", "")

        # 5. GZip compression on /api/benchmarks (> 500 bytes)
        bench_res = await client.get(
            "/api/benchmarks",
            headers={**headers, "Accept-Encoding": "gzip"},
        )
        assert bench_res.status_code == 200
        assert "gzip" in bench_res.headers.get("content-encoding", "").lower()

        # 6. Admin TTL cache warm hit + invalidation on mutation
        ov_1 = await client.get("/api/admin/overview", headers=headers)
        assert ov_1.status_code == 200
        assert ov_1.json()["total_scans"] == 1
        assert admin_cache.size() >= 1

        # Mutate peer review flag -> triggers cache invalidation
        flag_res = await client.patch(
            f"/api/scans/{scan_id}/peer-review",
            headers=headers,
            json={"flagged": True, "note": "Cache invalidation check"},
        )
        assert flag_res.status_code == 200
        assert admin_cache.size() == 0

        # 7. Benchmark 10 consecutive indexed /api/history and /api/admin/overview warm queries
        # Warm once first
        await client.get("/api/history?limit=100", headers=headers)
        await client.get("/api/admin/overview", headers=headers)

        t_hist_start = time.perf_counter()
        for _ in range(10):
            r = await client.get("/api/history?limit=100", headers=headers)
            assert r.status_code == 200
        hist_avg_ms = ((time.perf_counter() - t_hist_start) * 1000.0) / 10.0

        t_ov_start = time.perf_counter()
        for _ in range(10):
            r = await client.get("/api/admin/overview", headers=headers)
            assert r.status_code == 200
        ov_avg_ms = ((time.perf_counter() - t_ov_start) * 1000.0) / 10.0

        assert hist_avg_ms < 50.0, f"Expected warm /api/history < 50ms avg, got {hist_avg_ms:.2f}ms"
        assert ov_avg_ms < 50.0, f"Expected warm /api/admin/overview < 50ms avg, got {ov_avg_ms:.2f}ms"
