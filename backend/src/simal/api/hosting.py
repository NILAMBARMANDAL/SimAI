"""Hosted demo boundary. All provider credentials stay server-side."""

import os
from secrets import compare_digest
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


def configure_hosting(app: FastAPI, manager) -> None:
    settings = manager.settings
    production = settings.app_env.lower() == "production" or bool(os.getenv("RENDER"))
    password = settings.demo_access_code
    code = password.get_secret_value().strip().encode() if password else b""
    if production and len(code) < 16:
        raise RuntimeError("Set DEMO_ACCESS_CODE to at least 16 characters")
    origins = [
        item.strip().rstrip("/")
        for item in settings.frontend_origins.split(",")
        if item.strip()
    ]
    if not origins and not production:
        origins = [
            str(item).rstrip("/") for item in manager.config.frontend.allowed_origins
        ]
    for origin in origins:
        url = urlsplit(origin)
        if (
            not url.hostname
            or url.username
            or url.path
            or url.query
            or url.fragment
            or "*" in origin
            or url.scheme not in ("http", "https")
            or (production and url.scheme != "https")
        ):
            raise RuntimeError("FRONTEND_ORIGINS must contain exact site origins")
    if settings.tts_development_mode is not None:
        updated = manager.params.tts.model_copy(
            update={"development_mode": settings.tts_development_mode}
        )
        manager.params = manager.params.model_copy(update={"tts": updated})

    @app.middleware("http")
    async def protect_demo(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            if code and not compare_digest(
                request.headers.get("x-demo-code", "").encode(), code
            ):
                return JSONResponse(
                    {"detail": "Enter the correct demo code to continue."},
                    status_code=401,
                )
            size = request.headers.get("content-length")
            limit = manager.config.audio.max_file_size_mb * 1024 * 1024 + 65536
            if size and (not size.isdecimal() or len(size) > 12 or int(size) > limit):
                return JSONResponse({"detail": "Upload too large."}, status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    # CORS runs before the access check so browsers can preflight.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "X-Demo-Code"],
    )
