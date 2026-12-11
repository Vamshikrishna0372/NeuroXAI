"""Async Motor MongoDB connection lifecycle, index setup, and admin seeding."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo.errors import DuplicateKeyError

from app.config import get_settings

DEFAULT_ADMIN_EMAIL = "admin@neuroxai.local"
DEFAULT_ADMIN_PASSWORD = "Admin@NeuroXAI2026"

_client: Optional[AsyncIOMotorClient] = None
_database: Optional[AsyncIOMotorDatabase] = None
_active_mongodb_url: str = ""
_last_ping_ms: Optional[float] = None


def detect_storage_mode(db: Optional[AsyncIOMotorDatabase] = None, mongodb_url: Optional[str] = None) -> str:
    """Classify the active persistence backend without exposing connection credentials."""
    target_db = db if db is not None else _database
    if target_db is not None:
        client = getattr(target_db, "client", None)
        client_mod = type(client).__module__.lower() if client is not None else ""
        if "mongomock" in client_mod:
            return "in_memory"

    raw_url = (mongodb_url or _active_mongodb_url or get_settings().MONGODB_URL).strip().lower()
    if raw_url.startswith("mongodb+srv://") or ".mongodb.net" in raw_url:
        return "mongodb_atlas"
    if _client is not None or target_db is not None:
        return "local_mongo"
    return "in_memory"


async def measure_db_ping_ms(db: Optional[AsyncIOMotorDatabase] = None) -> Tuple[bool, Optional[float], str]:
    """Measure live MongoDB command round-trip ping latency in milliseconds."""
    target_db = db if db is not None else _database
    if target_db is None:
        return False, None, "in_memory"

    storage_mode = detect_storage_mode(target_db)
    t0 = time.perf_counter()
    try:
        if _client is not None and storage_mode != "in_memory":
            await _client.admin.command("ping")
        else:
            await target_db.command("ping")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return True, elapsed_ms, storage_mode
    except Exception:
        # In-memory mock fallback if admin ping command is unsupported
        try:
            t1 = time.perf_counter()
            await target_db["users"].find_one({}, {"_id": 1})
            elapsed_ms = round((time.perf_counter() - t1) * 1000.0, 2)
            return True, elapsed_ms, "in_memory" if storage_mode != "mongodb_atlas" else storage_mode
        except Exception:
            return False, None, storage_mode


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    """Create required unique and compound query indexes on users, scans, and audit_logs."""
    users = db["users"]
    await users.create_index("email", unique=True, name="idx_users_email_unique")
    await users.create_index([("role", 1), ("is_active", 1)], name="idx_users_role_active")
    await users.create_index([("created_at", -1)], name="idx_users_created_desc")

    scans = db["scans"]
    await scans.create_index("scan_id", unique=True, name="idx_scans_scan_id_unique")
    await scans.create_index([("user_id", 1), ("created_at", -1)], name="idx_scans_user_created")
    await scans.create_index(
        [("user_id", 1), ("predicted_class", 1), ("created_at", -1)],
        name="idx_scans_user_class_created",
    )
    await scans.create_index(
        [("user_id", 1), ("peer_review_flagged", 1), ("created_at", -1)],
        name="idx_scans_user_flagged_created",
    )
    await scans.create_index(
        [("predicted_class", 1), ("created_at", -1)],
        name="idx_scans_class_created",
    )

    audit_logs = db["audit_logs"]
    await audit_logs.create_index([("created_at", -1)], name="idx_audit_logs_created_desc")


async def record_audit_log(
    db: AsyncIOMotorDatabase,
    *,
    action: str,
    actor_id: str,
    actor_email: str,
    target_id: Optional[str] = None,
    detail: str = "",
) -> None:
    """Best-effort insert into the audit_logs collection without blocking requests."""
    try:
        await db["audit_logs"].insert_one(
            {
                "action": action,
                "actor_id": actor_id,
                "actor_email": actor_email,
                "target_id": target_id,
                "detail": detail,
                "created_at": datetime.now(timezone.utc),
            }
        )
    except Exception:
        pass


async def seed_default_admin(db: AsyncIOMotorDatabase) -> Dict[str, Any]:
    """Idempotently ensure the default NeuroXAI system administrator exists."""
    from app.security import hash_password

    users = db["users"]
    existing = await users.find_one({"email": DEFAULT_ADMIN_EMAIL})
    if existing is not None:
        return existing

    existing_any_admin = await users.find_one({"role": "admin"})
    if existing_any_admin is not None:
        return existing_any_admin

    admin_doc: Dict[str, Any] = {
        "full_name": "System Administrator",
        "email": DEFAULT_ADMIN_EMAIL,
        "hashed_password": hash_password(DEFAULT_ADMIN_PASSWORD),
        "role": "admin",
        "specialization": "System Governance & Neuroradiology QA",
        "is_active": True,
        "created_at": datetime.now(timezone.utc),
    }

    try:
        result = await users.insert_one(admin_doc)
        admin_doc["_id"] = result.inserted_id
        return admin_doc
    except DuplicateKeyError:
        existing_after = await users.find_one({"email": DEFAULT_ADMIN_EMAIL})
        if existing_after is not None:
            return existing_after
        raise


async def connect_to_mongo(
    mongodb_url: Optional[str] = None,
    db_name: Optional[str] = None,
) -> AsyncIOMotorDatabase:
    """Initialize pooled Motor client, verify ping latency, ensure indexes, and seed admin."""
    global _client, _database, _active_mongodb_url, _last_ping_ms
    settings = get_settings()
    url = mongodb_url or settings.MONGODB_URL
    name = db_name or settings.MONGODB_DB_NAME
    _active_mongodb_url = url

    client = AsyncIOMotorClient(
        url,
        maxPoolSize=30,
        minPoolSize=2,
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000,
        retryWrites=True,
    )
    try:
        t0 = time.perf_counter()
        await client.admin.command("ping")
        _last_ping_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    except Exception:
        client.close()
        _client = None
        _database = None
        _last_ping_ms = None
        raise

    _client = client
    _database = _client[name]

    await ensure_indexes(_database)
    await seed_default_admin(_database)
    return _database


async def close_mongo_connection() -> None:
    """Close active Motor client connection cleanly."""
    global _client, _database, _active_mongodb_url, _last_ping_ms
    if _client is not None:
        _client.close()
    _client = None
    _database = None
    _active_mongodb_url = ""
    _last_ping_ms = None


def set_database(db: Optional[AsyncIOMotorDatabase]) -> None:
    """Override the active database handle (used in isolated tests)."""
    global _database
    _database = db


def get_database() -> AsyncIOMotorDatabase:
    """FastAPI dependency returning the active async MongoDB database handle."""
    if _database is None:
        raise RuntimeError("MongoDB connection is not initialized. Call connect_to_mongo() first.")
    return _database
