"""Automated Phase 4 tests for MongoDB indexes, admin seeding, bcrypt, JWT, and 2-role RBAC."""

from __future__ import annotations

import socket
import sys
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI
from mongomock_motor import AsyncMongoMockClient
from motor.motor_asyncio import AsyncIOMotorClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database import (  # noqa: E402
    DEFAULT_ADMIN_EMAIL,
    DEFAULT_ADMIN_PASSWORD,
    ensure_indexes,
    get_database,
    seed_default_admin,
)
from app.routes.auth_routes import router as auth_router  # noqa: E402
from app.security import (  # noqa: E402
    decode_access_token,
    hash_password,
    require_admin,
    require_doctor_or_admin,
    verify_password,
)


def _is_local_mongod_available(host: str = "127.0.0.1", port: int = 27017) -> bool:
    sock = socket.socket()
    sock.settimeout(0.8)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


@pytest_asyncio.fixture
async def test_db():
    """Provide an isolated neuroxai_test database (real Motor if mongod is up, else mongomock-motor)."""
    use_real = _is_local_mongod_available()
    if use_real:
        client: Any = AsyncIOMotorClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        db = client["neuroxai_test"]
        await client.drop_database("neuroxai_test")
    else:
        client = AsyncMongoMockClient()
        db = client["neuroxai_test"]

    await ensure_indexes(db)
    yield db

    if use_real:
        await client.drop_database("neuroxai_test")
    client.close()


@pytest_asyncio.fixture
async def async_client(test_db):
    """Build a FastAPI test app with auth routes and RBAC probe endpoints."""
    app = FastAPI()
    app.include_router(auth_router)

    @app.get("/test-rbac/clinician")
    async def clinician_probe(user: Dict[str, Any] = Depends(require_doctor_or_admin)):
        return {"id": user["id"], "role": user["role"]}

    @app.get("/test-rbac/admin-only")
    async def admin_probe(user: Dict[str, Any] = Depends(require_admin)):
        return {"id": user["id"], "role": user["role"]}

    app.dependency_overrides[get_database] = lambda: test_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


def test_bcrypt_password_hashing() -> None:
    raw = "ClinicianPass!2026"
    hashed = hash_password(raw)
    assert hashed != raw
    assert hashed.startswith("$2")
    assert verify_password(raw, hashed) is True
    assert verify_password("WrongPassword!2026", hashed) is False
    assert verify_password("", hashed) is False


@pytest.mark.asyncio
async def test_seed_default_admin_idempotent(test_db) -> None:
    admin_first = await seed_default_admin(test_db)
    admin_second = await seed_default_admin(test_db)

    assert admin_first["email"] == DEFAULT_ADMIN_EMAIL
    assert admin_first["role"] == "admin"
    assert admin_first["is_active"] is True
    assert admin_first["_id"] == admin_second["_id"]

    count = await test_db["users"].count_documents({"email": DEFAULT_ADMIN_EMAIL})
    assert count == 1


@pytest.mark.asyncio
async def test_register_login_rbac_and_deactivation(test_db, async_client: httpx.AsyncClient) -> None:
    await seed_default_admin(test_db)

    # 1. Register doctor (extra 'role: admin' field must be ignored)
    reg_res = await async_client.post(
        "/api/auth/register",
        json={
            "full_name": "Dr. Priya Nair",
            "email": "priya.nair@hospital.org",
            "password": "StrongPassword123!",
            "specialization": "Neuro-Oncology",
            "role": "admin",
        },
    )
    assert reg_res.status_code == 201
    reg_body = reg_res.json()
    assert reg_body["token_type"] == "bearer"
    assert reg_body["user"]["role"] == "doctor"
    assert reg_body["user"]["is_active"] is True
    doctor_token = reg_body["access_token"]

    claims = decode_access_token(doctor_token)
    assert claims["email"] == "priya.nair@hospital.org"
    assert claims["role"] == "doctor"

    # 2. Duplicate registration returns 409 Conflict
    dup_res = await async_client.post(
        "/api/auth/register",
        json={
            "full_name": "Dr. Priya Duplicate",
            "email": "PRIYA.NAIR@hospital.org",
            "password": "StrongPassword123!",
            "specialization": "Radiology",
        },
    )
    assert dup_res.status_code == 409

    # 3. Login with wrong password returns 401
    bad_login = await async_client.post(
        "/api/auth/login",
        json={"email": "priya.nair@hospital.org", "password": "IncorrectPassword"},
    )
    assert bad_login.status_code == 401

    # 4. Doctor login succeeds
    doc_login = await async_client.post(
        "/api/auth/login",
        json={"email": "priya.nair@hospital.org", "password": "StrongPassword123!"},
    )
    assert doc_login.status_code == 200
    doctor_token = doc_login.json()["access_token"]

    # 5. Seeded Admin login succeeds
    admin_login = await async_client.post(
        "/api/auth/login",
        json={"email": DEFAULT_ADMIN_EMAIL, "password": DEFAULT_ADMIN_PASSWORD},
    )
    assert admin_login.status_code == 200
    assert admin_login.json()["user"]["role"] == "admin"
    admin_token = admin_login.json()["access_token"]

    # 6. /api/auth/me and RBAC enforcement
    unauth_me = await async_client.get("/api/auth/me")
    assert unauth_me.status_code == 401

    bad_token_me = await async_client.get(
        "/api/auth/me",
        headers={"Authorization": "Bearer invalid.jwt.token"},
    )
    assert bad_token_me.status_code == 401

    doc_headers = {"Authorization": f"Bearer {doctor_token}"}
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    doc_me = await async_client.get("/api/auth/me", headers=doc_headers)
    assert doc_me.status_code == 200
    assert doc_me.json()["email"] == "priya.nair@hospital.org"

    assert (await async_client.get("/test-rbac/clinician", headers=doc_headers)).status_code == 200
    assert (await async_client.get("/test-rbac/admin-only", headers=doc_headers)).status_code == 403

    assert (await async_client.get("/test-rbac/clinician", headers=admin_headers)).status_code == 200
    assert (await async_client.get("/test-rbac/admin-only", headers=admin_headers)).status_code == 200

    # 7. Deactivated account must be rejected with 403 on login & protected routes
    await test_db["users"].update_one(
        {"email": "priya.nair@hospital.org"},
        {"$set": {"is_active": False}},
    )
    assert (await async_client.get("/api/auth/me", headers=doc_headers)).status_code == 403
    assert (await async_client.get("/test-rbac/clinician", headers=doc_headers)).status_code == 403
    deactivated_login = await async_client.post(
        "/api/auth/login",
        json={"email": "priya.nair@hospital.org", "password": "StrongPassword123!"},
    )
    assert deactivated_login.status_code == 403
