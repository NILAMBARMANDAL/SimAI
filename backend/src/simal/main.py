from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from simal.api.lifespan import lifespan
from simal.api.routes import router
from simal.config.configuration import ConfigurationManager


def create_app() -> FastAPI:
    """Create the SimAI application."""

    manager = ConfigurationManager()

    config = manager.config

    application = FastAPI(
        title=config.app.name,
        version=config.app.version,
        description=(
            "Voice-based AI simulation platform for healthcare communication training."
        ),
        debug=config.app.debug,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    application.state.manager = manager

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            str(origin).rstrip("/") for origin in config.frontend.allowed_origins
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    application.include_router(router)

    @application.get("/", tags=["Application"])
    async def root() -> dict:

        return {
            "application": config.app.name,
            "version": config.app.version,
            "message": "SimAI backend is running",
            "documentation": "/docs",
        }

    @application.get("/health", tags=["Health"])
    async def health_check() -> dict:

        return {
            "status": "healthy",
            "application": config.app.name,
            "version": config.app.version,
        }

    manager.logger.info("FastAPI application initialized")

    return application


app = create_app()
