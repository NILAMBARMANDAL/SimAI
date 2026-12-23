import json
from unittest.mock import AsyncMock

import pytest

from simal.components.persona_engine import PersonaEngine
from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import (
    ConsentStatus,
    Emotion,
    MargaretResponse,
)
from simal.entity.llm_entity import LLMResponse, TokenUsage
from simal.entity.persona_entity import PersonaResult
from simal.exception import LLMError, PersonaError
from simal.prompts.persona_prompt import build_persona_prompt


@pytest.fixture
def manager():
    return ConfigurationManager()


@pytest.fixture
def mock_llm():
    return AsyncMock()


@pytest.fixture
def engine(manager, mock_llm):

    return PersonaEngine(
        manager=manager,
        llm_service=mock_llm,
    )


@pytest.fixture
def valid_response():

    return {
        "response_text": "I'd rather finish my tea first.",
        "emotion": "calm",
        "student_behavior": "polite",
        "consent_status": "deferred",
        "expressed_concerns": [],
        "memory_updates": [],
        "voice_style": "natural",
    }


@pytest.fixture
def llm_response(valid_response):

    return LLMResponse(
        text=json.dumps(valid_response),
        model="test-model",
        latency_seconds=1.2,
        token_usage=TokenUsage(
            input_tokens=200,
            output_tokens=50,
            total_tokens=250,
        ),
        attempts=1,
    )


# ============================================================
# Prompt Generation Tests
# ============================================================


def test_prompt_is_string(manager):

    prompt = build_persona_prompt(manager.params)

    assert isinstance(prompt, str)
    assert prompt.strip()


def test_prompt_character_identity(manager):

    prompt = build_persona_prompt(manager.params)

    assert "Margaret" in prompt
    assert "82" in prompt
    assert "primary school teacher" in prompt


def test_prompt_privacy(manager):

    prompt = build_persona_prompt(manager.params)

    assert "husband" not in prompt.lower()
    assert "widowed" not in prompt.lower()


def test_prompt_consent(manager):

    prompt = build_persona_prompt(manager.params)

    assert "CONSENT AND AUTONOMY" in prompt


def test_prompt_voice_consistency(manager):

    prompt = build_persona_prompt(manager.params)

    assert "female speaker" in prompt


def test_student_initiated_conversation(manager):

    prompt = build_persona_prompt(manager.params)

    assert "Allow the student to initiate" in prompt


# ============================================================
# Persona Engine Tests
# ============================================================


def test_engine_initialization(engine):

    assert isinstance(engine, PersonaEngine)

    assert isinstance(engine.system_prompt, str)

    assert engine.system_prompt.strip()


def test_character_information(engine):

    character = engine.get_character_info()

    assert character["name"] == "Margaret"
    assert character["age"] == 82
    assert character["gender"] == "female"


def test_valid_response_parsing(
    engine,
    valid_response,
):

    result = engine._validate_response(json.dumps(valid_response))

    assert isinstance(result, MargaretResponse)

    assert result.emotion == Emotion.CALM

    assert result.consent_status == ConsentStatus.DEFERRED


def test_invalid_json(engine):

    with pytest.raises(PersonaError):
        engine._validate_response("invalid json")


def test_incomplete_response(engine):

    with pytest.raises(PersonaError):
        engine._validate_response('{"emotion": "calm"}')


# ============================================================
# Asynchronous Generation Tests
# ============================================================


@pytest.mark.asyncio
async def test_successful_generation(
    engine,
    mock_llm,
    llm_response,
):

    mock_llm.generate_response.return_value = llm_response

    result = await engine.generate("Good morning Margaret.")

    assert isinstance(result, PersonaResult)

    assert result.response.emotion == Emotion.CALM

    assert result.latency_seconds == 1.2

    assert result.token_usage.total_tokens == 250

    assert result.attempts == 1

    mock_llm.generate_response.assert_awaited_once_with(
        system_prompt=engine.system_prompt,
        user_message="Good morning Margaret.",
        response_schema=MargaretResponse,
    )


@pytest.mark.asyncio
async def test_empty_student_message(engine):

    with pytest.raises(PersonaError):
        await engine.generate("   ")


@pytest.mark.asyncio
async def test_invalid_student_message_type(engine):

    with pytest.raises(PersonaError):
        await engine.generate(None)


@pytest.mark.asyncio
async def test_llm_failure(engine, mock_llm):

    mock_llm.generate_response.side_effect = LLMError("Simulated API failure")

    with pytest.raises(PersonaError):
        await engine.generate("Hello Margaret")


@pytest.mark.asyncio
async def test_invalid_llm_output(
    engine,
    mock_llm,
    llm_response,
):

    mock_llm.generate_response.return_value = llm_response.model_copy(
        update={"text": "Invalid JSON output"}
    )

    with pytest.raises(PersonaError):
        await engine.generate("Hello Margaret")
