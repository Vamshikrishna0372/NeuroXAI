"""Single-terminal FastAPI entrypoint hosting both REST API and in-process AI predictor."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response

from app.config import get_settings
from app.database import (
    close_mongo_connection,
    connect_to_mongo,
    get_database,
    measure_db_ping_ms,
)
from app.ml.predictor import get_predictor
from app.routes.admin_routes import admin_router, benchmarks_router
from app.routes.auth_routes import router as auth_router
from app.routes.scan_routes import router as scan_router
from app.schemas import HealthResponse

logger = logging.getLogger(__name__)


class CachedUploadsStaticFiles(StaticFiles):
    """Serve immutable scan image artifacts under /uploads with long-lived Cache-Control."""

    async def get_response(self, path: str, scope) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize directories, MongoDB, admin seed, and in-process AI artifacts."""
    settings = get_settings()
    settings.ensure_directories()

    try:
        await connect_to_mongo(settings.MONGODB_URL, settings.MONGODB_DB_NAME)
        logger.info("Connected to MongoDB database '%s'.", settings.MONGODB_DB_NAME)
    except Exception as exc:
        logger.warning("MongoDB startup connection deferred/unavailable: %s", exc)

    predictor = get_predictor()
    loaded = predictor.load(settings.ARTIFACTS_DIR)
    if loaded:
        logger.info(
            "NeuroXAI in-process AI model loaded (%d/%d GWO features).",
            predictor.selected_features_count,
            predictor.total_features_count,
        )
    else:
        logger.warning("NeuroXAI AI artifacts not loaded yet: %s", predictor.load_error)

    try:
        yield
    finally:
        await close_mongo_connection()


def create_app() -> FastAPI:
    settings = get_settings()
    settings.ensure_directories()

    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )

    application.add_middleware(GZipMiddleware, minimum_size=500)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=r"https://neuro-xai-.*\.vercel\.app",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.mount(
        "/uploads",
        CachedUploadsStaticFiles(directory=str(settings.UPLOADS_DIR)),
        name="uploads",
    )

    application.include_router(auth_router)
    application.include_router(scan_router)
    application.include_router(admin_router)
    application.include_router(benchmarks_router)

    @application.get("/", tags=["Health"])
    async def root_status() -> dict[str, str]:
        return {
            "service": settings.APP_NAME,
            "status": "ok",
            "health": "/api/health",
        }

    @application.get("/api/health", response_model=HealthResponse, tags=["Health"])
    async def health_check() -> HealthResponse:
        predictor = get_predictor()
        db_connected = False
        db_ping_ms = None
        storage_mode = "in_memory"
        try:
            db = get_database()
            db_connected, db_ping_ms, storage_mode = await measure_db_ping_ms(db)
        except Exception:
            db_connected = False

        return HealthResponse(
            status="ok",
            model_status="ready" if predictor.is_loaded else "pending",
            model_ready=predictor.is_loaded,
            database=storage_mode if db_connected else "offline",
            database_connected=db_connected,
            db_ping_ms=db_ping_ms,
            storage_mode=storage_mode,
            model_loaded=predictor.is_loaded,
            selected_features=predictor.selected_features_count,
            total_features=predictor.total_features_count,
            load_error=predictor.load_error,
        )

    return application


app = create_app()
