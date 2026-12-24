from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio

from simal.api.dependencies import get_services
from simal.components.session_manager import SessionManager
from simal.exception import (
    AudioValidationError,
    FeedbackError,
    SessionError,
    SpeechToTextError,
)
from simal.main import create_app

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def application():
    return create_app()


@pytest.fixture
def services(application):

    manager = application.state.manager

    sessions = SessionManager(manager)

    simulation = MagicMock()

    simulation.pause_session.side_effect = sessions.pause_session

    simulation.complete_session = AsyncMock()

    voice = MagicMock()

    voice.process_text = AsyncMock()

    voice.process_audio = AsyncMock()

    result = SimpleNamespace(
        manager=manager,
        sessions=sessions,
        simulation=simulation,
        voice=voice,
    )

    yield result

    sessions.close_all_sessions()


@pytest_asyncio.fixture
async def client(application, services):

    application.dependency_overrides[get_services] = lambda: services

    transport = httpx.ASGITransport(app=application)

    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as test_client:
            yield test_client

    finally:
        application.dependency_overrides.clear()


def create_mock_result(session_id):

    simulation = SimpleNamespace(
        session_id=session_id,
        response_text="Good morning, dear.",
        response_source=SimpleNamespace(value="margaret"),
        status=SimpleNamespace(value="active"),
        requires_trainer=False,
        requires_confirmation=False,
        is_margaret_response=True,
        feedback=None,
    )

    return SimpleNamespace(
        simulation=simulation,
        transcription=None,
        speech=None,
        total_latency_seconds=0.5,
    )


# ============================================================
# Application Tests
# ============================================================


@pytest.mark.asyncio
async def test_root(client):

    response = await client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == "SimAI"


@pytest.mark.asyncio
async def test_health(client):

    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@pytest.mark.asyncio
async def test_openapi_schema(client):

    response = await client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/api/v1/sessions" in paths
    assert "/api/v1/sessions/{session_id}/text" in paths
    assert "/api/v1/sessions/{session_id}/audio" in paths
    assert "/api/v1/sessions/{session_id}/pause" in paths
    assert "/api/v1/sessions/{session_id}/end" in paths


@pytest.mark.asyncio
async def test_allowed_cors_origin(client):

    response = await client.options(
        "/api/v1/sessions",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 200

    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


@pytest.mark.asyncio
async def test_disallowed_cors_origin(client):

    response = await client.options(
        "/api/v1/sessions",
        headers={
            "Origin": "https://example.com",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert "access-control-allow-origin" not in response.headers


# ============================================================
# Session Tests
# ============================================================


@pytest.mark.asyncio
async def test_create_session(client):

    response = await client.post("/api/v1/sessions")

    assert response.status_code == 201

    data = response.json()

    assert data["session_id"]
    assert data["status"] == "active"
    assert data["timeout_minutes"] > 0


@pytest.mark.asyncio
async def test_session_isolation(client):

    first = await client.post("/api/v1/sessions")
    second = await client.post("/api/v1/sessions")

    assert first.json()["session_id"] != second.json()["session_id"]


@pytest.mark.asyncio
async def test_invalid_session_identifier(client):

    response = await client.post(
        "/api/v1/sessions/invalid/text",
        json={"message": "Hello"},
    )

    assert response.status_code == 422


# ============================================================
# Text Conversation Tests
# ============================================================


@pytest.mark.asyncio
async def test_text_conversation(client, services):

    session = services.sessions.create_session()

    services.voice.process_text.return_value = create_mock_result(session.session_id)

    response = await client.post(
        f"/api/v1/sessions/{session.session_id}/text",
        json={"message": "Good morning Margaret."},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["response_source"] == "margaret"
    assert data["response_text"] == "Good morning, dear."
    assert data["status"] == "active"

    services.voice.process_text.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        "a" * 2001,
    ],
)
async def test_invalid_text_message(client, services, message):

    response = await client.post(
        f"/api/v1/sessions/{uuid4()}/text",
        json={"message": message},
    )

    assert response.status_code == 422

    services.voice.process_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_text_message(client):

    response = await client.post(
        f"/api/v1/sessions/{uuid4()}/text",
        json={},
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_unexpected_input_fields(client):

    response = await client.post(
        f"/api/v1/sessions/{uuid4()}/text",
        json={
            "message": "Hello",
            "unexpected": True,
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_unavailable_session(client, services):

    services.voice.process_text.side_effect = SessionError("Session unavailable")

    response = await client.post(
        f"/api/v1/sessions/{uuid4()}/text",
        json={"message": "Hello"},
    )

    assert response.status_code == 409


# ============================================================
# Audio Tests
# ============================================================


@pytest.mark.asyncio
async def test_audio_conversation(client, services):

    session = services.sessions.create_session()

    result = create_mock_result(session.session_id)

    result.transcription = SimpleNamespace(text="Good morning Margaret.")

    services.voice.process_audio.return_value = result

    response = await client.post(
        f"/api/v1/sessions/{session.session_id}/audio",
        files={
            "audio": (
                "recording.webm",
                b"mock audio",
                "audio/webm",
            )
        },
    )

    assert response.status_code == 200

    assert response.json()["transcription"] == ("Good morning Margaret.")

    services.voice.process_audio.assert_awaited_once()


@pytest.mark.asyncio
async def test_missing_audio(client):

    response = await client.post(
        f"/api/v1/sessions/{uuid4()}/audio",
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_invalid_audio(client, services):

    services.voice.process_audio.side_effect = AudioValidationError("Invalid audio")

    response = await client.post(
        f"/api/v1/sessions/{uuid4()}/audio",
        files={
            "audio": (
                "fake.wav",
                b"invalid",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,reason,expected",
    [
        (None, "unknown", 502),
        (401, "provider", 503),
        (403, "provider", 503),
        (429, "provider", 429),
        (400, "provider", 422),
        (None, "empty", 422),
        (None, "timeout", 504),
    ],
)
async def test_stt_failure(client, services, provider, reason, expected):

    services.voice.process_audio.side_effect = SpeechToTextError(
        "private payload", status=provider, reason=reason
    )

    response = await client.post(
        f"/api/v1/sessions/{uuid4()}/audio",
        files={
            "audio": (
                "recording.wav",
                b"mock",
                "audio/wav",
            )
        },
    )

    assert response.status_code == expected
    assert "private payload" not in response.text


# ============================================================
# Session Controls
# ============================================================


@pytest.mark.asyncio
async def test_pause_session(client, services):

    session = services.sessions.create_session()

    response = await client.post(f"/api/v1/sessions/{session.session_id}/pause")

    assert response.status_code == 200
    assert response.json()["status"] == "paused"
    assert session.is_paused


@pytest.mark.asyncio
async def test_pause_unknown_session(client):

    response = await client.post(f"/api/v1/sessions/{uuid4()}/pause")

    assert response.status_code == 409


@pytest.mark.asyncio
async def test_end_session(client, services):

    session = services.sessions.create_session()

    feedback = MagicMock()

    feedback.session_id = session.session_id

    feedback.model_dump.return_value = {
        "report": {"summary": "You communicated respectfully."}
    }

    services.simulation.complete_session.return_value = feedback

    response = await client.post(f"/api/v1/sessions/{session.session_id}/end")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "terminated"
    assert data["feedback"] is not None

    services.simulation.complete_session.assert_awaited_once_with(
        session_id=session.session_id
    )


@pytest.mark.asyncio
async def test_end_unknown_session(client, services):

    services.simulation.complete_session.side_effect = SessionError(
        "Session unavailable"
    )

    response = await client.post(f"/api/v1/sessions/{uuid4()}/end")

    assert response.status_code == 409


@pytest.mark.asyncio
async def test_feedback_failure(client, services):

    services.simulation.complete_session.side_effect = FeedbackError(
        "Feedback unavailable"
    )

    response = await client.post(f"/api/v1/sessions/{uuid4()}/end")

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_feedback_session_mismatch(client, services):

    feedback = MagicMock()

    feedback.session_id = uuid4()

    services.simulation.complete_session.return_value = feedback

    response = await client.post(f"/api/v1/sessions/{uuid4()}/end")

    assert response.status_code == 500


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["audio", "text"])
@pytest.mark.parametrize("status", [429, 502, 503, 504])
async def test_persona_failure_and_recovery(client, services, mode, status):
    from simal.exception import LLMError, PersonaError

    session = services.sessions.create_session()
    sid = session.session_id
    error = PersonaError("private dialogue")
    wrapped = LLMError("private details")
    root = TimeoutError() if status == 504 else RuntimeError("private payload")
    if status in (429, 503):
        root.code = status
    wrapped.__cause__ = root
    error.__cause__ = wrapped
    method = getattr(services.voice, "process_" + mode)
    method.side_effect = [error, create_mock_result(sid)]
    url = f"/api/v1/sessions/{sid}/{mode}"
    body = (
        {"files": {"audio": ("sample.webm", b"mock", "audio/webm")}}
        if mode == "audio"
        else {"json": {"message": "Hello"}}
    )
    origin = "http://localhost:5173"
    response = await client.post(url, headers={"Origin": origin}, **body)
    assert response.status_code == status
    assert response.headers["access-control-allow-origin"] == origin
    assert response.json()["detail"]
    assert "private" not in response.text
    assert (await client.post(url, **body)).status_code == 200
