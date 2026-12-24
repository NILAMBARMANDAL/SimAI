import httpx
import pytest

from simal.main import create_app


def test_production_requires_code(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DEMO_ACCESS_CODE", "short")
    with pytest.raises(RuntimeError, match="DEMO_ACCESS_CODE"):
        create_app()


@pytest.mark.asyncio
async def test_production_demo(monkeypatch):
    code = "demo-only-test-secret"
    origin = "https://my-simai.vercel.app"
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DEMO_ACCESS_CODE", code)
    monkeypatch.setenv("FRONTEND_ORIGINS", origin + "/,https://other.hf.space")
    monkeypatch.setenv("TTS_DEVELOPMENT_MODE", "false")
    app = create_app()
    assert not app.state.manager.params.tts.development_mode
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://test"
    ) as client:
        path = "/api/v1/sessions"
        assert (await client.get("/health")).status_code == 200
        assert (await client.post(path)).status_code == 401
        assert (
            await client.post(path, headers={"X-Demo-Code": "bad"})
        ).status_code == 401
        # No lifespan on this test transport, so authorized access reaches the 503 dependency.
        assert (
            await client.post(path, headers={"X-Demo-Code": code})
        ).status_code == 503
        for site in (origin, "https://other.hf.space", "https://untrusted.example"):
            r = await client.options(
                path,
                headers={
                    "origin": site,
                    "access-control-request-method": "POST",
                    "access-control-request-headers": "x-demo-code",
                },
            )
            assert r.status_code == (400 if "untrusted" in site else 200)


@pytest.mark.asyncio
async def test_no_provider_keys_disables_session_creation(monkeypatch):
    from simal.api.lifespan import lifespan

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DEMO_ACCESS_CODE", "test-no-keys-available")
    app = create_app()
    app.state.manager.settings.gemini_api_key = None
    async with lifespan(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="https://test"
        ) as client:
            assert not (await client.get("/health")).json()["simulation_ready"]
            r = await client.post(
                "/api/v1/sessions", headers={"X-Demo-Code": "test-no-keys-available"}
            )
            assert r.status_code == 503
