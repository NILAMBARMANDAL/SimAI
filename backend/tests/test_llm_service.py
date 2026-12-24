from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai import errors
from pydantic import SecretStr, ValidationError

from simal.entity.llm_entity import LLMResponse, TokenUsage
from simal.exception import ConfigurationError, LLMError
from simal.services.llm_service import LLMService

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def manager():

    manager = MagicMock()

    manager.config.llm.model = "gemini-3.1-flash-lite"

    manager.params.llm.temperature = 0.7
    manager.params.llm.max_output_tokens = 200
    manager.params.llm.timeout_seconds = 20
    manager.params.llm.max_retries = 2

    manager.settings.gemini_api_key = SecretStr("test-api-key")

    return manager


@pytest.fixture
def mock_client(monkeypatch):

    client = MagicMock()

    client.aio.models.generate_content = AsyncMock()

    client.aio.aclose = AsyncMock()

    monkeypatch.setattr(
        "simal.services.llm_service.genai.Client",
        MagicMock(return_value=client),
    )

    return client


@pytest.fixture
def service(manager, mock_client):

    return LLMService(manager)


@pytest.fixture
def mock_response():

    return SimpleNamespace(
        text="I'd rather have my shower later.",
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=20,
            total_token_count=120,
        ),
    )


# ============================================================
# Initialization Tests
# ============================================================


def test_service_initialization(service):

    assert service.model == "gemini-3.1-flash-lite"


def test_missing_model(manager, mock_client):

    manager.config.llm.model = None

    with pytest.raises(ConfigurationError):
        LLMService(manager)


def test_missing_api_key(manager, mock_client):

    manager.settings.gemini_api_key = None

    with pytest.raises(ConfigurationError):
        LLMService(manager)


# ============================================================
# Response Entity Tests
# ============================================================


def test_token_usage():

    usage = TokenUsage(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )

    assert usage.input_tokens == 100
    assert usage.output_tokens == 20
    assert usage.total_tokens == 120


def test_negative_token_count():

    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=-10)


def test_invalid_latency():

    with pytest.raises(ValidationError):
        LLMResponse(
            text="Hello",
            model="test-model",
            latency_seconds=-1,
            token_usage=TokenUsage(),
            attempts=1,
        )


# ============================================================
# Token Extraction Tests
# ============================================================


def test_extract_token_usage(service, mock_response):

    usage = service._extract_token_usage(mock_response)

    assert usage.input_tokens == 100
    assert usage.output_tokens == 20
    assert usage.total_tokens == 120


def test_missing_token_metadata(service):

    response = SimpleNamespace(usage_metadata=None)

    usage = service._extract_token_usage(response)

    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.total_tokens is None


# ============================================================
# Response Generation Tests
# ============================================================


@pytest.mark.asyncio
async def test_successful_generation(
    service,
    mock_client,
    mock_response,
):

    mock_client.aio.models.generate_content.return_value = mock_response

    response = await service.generate_response(
        system_prompt="You are Margaret.",
        user_message="Good morning.",
    )

    assert isinstance(response, LLMResponse)

    assert response.text == mock_response.text
    assert response.attempts == 1
    assert response.latency_seconds >= 0
    assert response.token_usage.total_tokens == 120

    mock_client.aio.models.generate_content.assert_awaited_once()


@pytest.mark.asyncio
async def test_empty_system_prompt(service):

    with pytest.raises(LLMError):
        await service.generate_response(
            system_prompt="",
            user_message="Hello",
        )


@pytest.mark.asyncio
async def test_empty_user_message(service):

    with pytest.raises(LLMError):
        await service.generate_response(
            system_prompt="You are Margaret.",
            user_message="   ",
        )


@pytest.mark.asyncio
async def test_empty_response(
    service,
    mock_client,
):

    mock_client.aio.models.generate_content.return_value = SimpleNamespace(text="")

    with pytest.raises(
        LLMError,
        match="empty response",
    ):
        await service.generate_response(
            system_prompt="You are Margaret.",
            user_message="Hello",
        )


# ============================================================
# Retry Tests
# ============================================================


@pytest.mark.asyncio
async def test_retry_after_timeout(
    service,
    mock_client,
    mock_response,
    monkeypatch,
):

    monkeypatch.setattr(
        "simal.services.llm_service.asyncio.sleep",
        AsyncMock(),
    )

    mock_client.aio.models.generate_content.side_effect = [
        TimeoutError(),
        mock_response,
    ]

    response = await service.generate_response(
        system_prompt="You are Margaret.",
        user_message="Hello",
    )

    assert response.attempts == 2

    assert mock_client.aio.models.generate_content.await_count == 2


@pytest.mark.asyncio
async def test_retry_exhaustion(
    service,
    mock_client,
    monkeypatch,
):

    monkeypatch.setattr(
        "simal.services.llm_service.asyncio.sleep",
        AsyncMock(),
    )

    mock_client.aio.models.generate_content.side_effect = TimeoutError()

    with pytest.raises(
        LLMError,
        match="failed after 3 attempts",
    ):
        await service.generate_response(
            system_prompt="You are Margaret.",
            user_message="Hello",
        )

    assert mock_client.aio.models.generate_content.await_count == 3


@pytest.mark.asyncio
async def test_non_retryable_api_error(
    service,
    mock_client,
):

    mock_client.aio.models.generate_content.side_effect = errors.APIError(
        400,
        {
            "error": {
                "message": "Invalid request",
                "code": 400,
            }
        },
    )

    with pytest.raises(LLMError):
        await service.generate_response(
            system_prompt="You are Margaret.",
            user_message="Hello",
        )

    assert mock_client.aio.models.generate_content.await_count == 1


# ============================================================
# Resource Cleanup
# ============================================================


@pytest.mark.asyncio
async def test_service_close(
    service,
    mock_client,
):

    await service.close()

    mock_client.aio.aclose.assert_awaited_once()

    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_empty_reply_recovers(service, mock_client, mock_response, monkeypatch):
    monkeypatch.setattr("simal.services.llm_service.asyncio.sleep", AsyncMock())
    mock_client.aio.models.generate_content.side_effect = [
        SimpleNamespace(text=""),
        mock_response,
    ]
    result = await service.generate_response("Fictional simulation", "Hello")
    assert result.attempts == 2
    assert result.text == mock_response.text


@pytest.mark.asyncio
async def test_exhausted_timeout_preserves_cause(service, mock_client, monkeypatch):
    monkeypatch.setattr("simal.services.llm_service.asyncio.sleep", AsyncMock())
    mock_client.aio.models.generate_content.side_effect = TimeoutError()
    with pytest.raises(LLMError) as info:
        await service.generate_response("Simulation", "Hello")
    assert isinstance(info.value.__cause__, TimeoutError)


@pytest.mark.asyncio
async def test_quota_failure_is_not_retried(service, mock_client):
    error = errors.APIError(429, {"error": {"code": 429, "message": "quota"}})
    mock_client.aio.models.generate_content.side_effect = error
    with pytest.raises(LLMError) as info:
        await service.generate_response("Simulation", "Hello")
    assert info.value.__cause__ is error
    mock_client.aio.models.generate_content.assert_awaited_once()
