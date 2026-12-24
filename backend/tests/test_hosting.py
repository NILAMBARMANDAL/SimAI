from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from simal.main import create_app


@pytest.mark.asyncio
async def test_public_session_creation(monkeypatch):
    from simal.api.lifespan import lifespan

    monkeypatch.setenv("APP_ENV", "production")
    for name in ("LLMService", "SpeechToTextService", "TextToSpeechService"):
        factory = MagicMock()
        factory.return_value.close = AsyncMock()
        monkeypatch.setattr(f"simal.api.lifespan.{name}", factory)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-ci-key")
    monkeypatch.setenv("GROQ_API_KEY", "fake-ci-key")
    app = create_app()
    async with lifespan(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="https://test"
        ) as client:
            result = await client.post("/api/v1/sessions")
            assert result.status_code in (200, 201)
            assert result.json()["session_id"]
            assert result.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_production_demo(monkeypatch):
    origin = "https://my-simai.vercel.app"
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("FRONTEND_ORIGINS", origin + "/,https://other.hf.space")
    monkeypatch.setenv("TTS_DEVELOPMENT_MODE", "false")
    app = create_app()
    assert not app.state.manager.params.tts.development_mode
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://test"
    ) as client:
        path = "/api/v1/sessions"
        assert (await client.get("/health")).status_code == 200
        assert (
            await client.post(path, headers={"content-length": "99999999"})
        ).status_code == 413
        for site in (origin, "https://other.hf.space", "https://untrusted.example"):
            r = await client.options(
                path,
                headers={
                    "origin": site,
                    "access-control-request-method": "POST",
                    "access-control-request-headers": "content-type",
                },
            )
            assert r.status_code == (400 if "untrusted" in site else 200)


@pytest.mark.asyncio
async def test_no_provider_keys_disables_session_creation(monkeypatch):
    from simal.api.lifespan import lifespan

    monkeypatch.setenv("APP_ENV", "production")
    app = create_app()
    app.state.manager.settings.gemini_api_key = None
    async with lifespan(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="https://test"
        ) as client:
            assert not (await client.get("/health")).json()["simulation_ready"]
            r = await client.post("/api/v1/sessions")
            assert r.status_code == 503
