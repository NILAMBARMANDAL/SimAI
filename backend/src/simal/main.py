from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from simal.config.configuration import ConfigurationManager

# ============================================================
# Application Configuration
# ============================================================

manager = ConfigurationManager()

config = manager.config

logger = manager.logger


# ============================================================
# FastAPI Application
# ============================================================


def create_app() -> FastAPI:
    """Create and configure the SimAI application."""

    application = FastAPI(
        title=config.app.name,
        version=config.app.version,
        description=(
            "Voice-based AI simulation platform for healthcare communication training."
        ),
        debug=config.app.debug,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ========================================================
    # Cross-Origin Resource Sharing
    # ========================================================

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            str(origin).rstrip("/") for origin in config.frontend.allowed_origins
        ],
        allow_credentials=False,
        allow_methods=[
            "GET",
            "POST",
            "OPTIONS",
        ],
        allow_headers=[
            "Content-Type",
            "Accept",
        ],
    )

    # ========================================================
    # Root Endpoint
    # ========================================================

    @application.get(
        "/",
        tags=["Application"],
    )
    async def root() -> dict:
        """Return basic application information."""

        return {
            "application": config.app.name,
            "version": config.app.version,
            "message": "SimAI backend is running",
            "documentation": "/docs",
        }

    # ========================================================
    # Health Check
    # ========================================================

    @application.get(
        "/health",
        tags=["Health"],
    )
    async def health_check() -> dict:
        """Confirm that the API is running."""

        return {
            "status": "healthy",
            "application": config.app.name,
            "version": config.app.version,
        }

    logger.info(
        "FastAPI application initialized | application=%s | version=%s",
        config.app.name,
        config.app.version,
    )

    return application


app = create_app()
