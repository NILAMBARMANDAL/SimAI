import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from simal.api.hosting import configure_hosting
from simal.api.lifespan import lifespan
from simal.api.routes import router
from simal.config.configuration import ConfigurationManager
from simal.exception import PersonaError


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

    configure_hosting(application, manager)

    @application.exception_handler(PersonaError)
    async def persona_failure(request: Request, exc: PersonaError) -> JSONResponse:
        # Keep provider payloads, audio, and dialogue out of logs and responses.
        cause = exc.__cause__ or exc
        root = cause.__cause__ or cause
        code = getattr(root, "code", None)
        if not isinstance(code, int):
            code = None
        status = 502
        detail = "Margaret's reply was unavailable. Please try your last message again."
        if code == 429:
            status = 429
            detail = "The conversation model reached its request limit. Wait before trying again."
        elif code in (401, 403):
            status = 503
            detail = "The conversation service could not authenticate. Check the server configuration."
        elif isinstance(root, (TimeoutError, httpx.TimeoutException)) or code in (
            408,
            504,
        ):
            status = 504
            detail = "Margaret's reply timed out. Please repeat your last message."
        elif isinstance(root, httpx.TransportError) or code in (500, 502, 503):
            status = 503
            detail = "The conversation service is temporarily unreachable. Please try again shortly."
        elif code in (400, 404):
            detail = "The conversation provider rejected the request. Check the model configuration."
        manager.logger.warning(
            "Persona generation failed | cause=%s | provider_status=%s | http=%d",
            type(root).__name__,
            code,
            status,
        )
        return JSONResponse(status_code=status, content={"detail": detail})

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
            "simulation_ready": getattr(application.state, "services", None)
            is not None,
            "application": config.app.name,
            "version": config.app.version,
        }

    manager.logger.info("FastAPI application initialized")

    return application


app = create_app()
