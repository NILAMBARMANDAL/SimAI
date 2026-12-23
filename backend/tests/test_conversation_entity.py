import pytest
from pydantic import ValidationError

from simal.entity.conversation_entity import (
    ConsentStatus,
    Emotion,
    MargaretResponse,
    MemoryType,
    VoiceStyle,
)


@pytest.fixture
def valid_response():

    return {
        "response_text": (
            "A warm towel would be lovely. Could we wait until after breakfast?"
        ),
        "emotion": "hopeful",
        "student_behavior": "empathetic",
        "consent_status": "deferred",
        "expressed_concerns": ["cold_bathroom"],
        "memory_updates": [
            {
                "memory_type": "student_name",
                "value": "Alex",
            },
            {
                "memory_type": "promise",
                "value": "Alex promised a warm towel.",
            },
        ],
        "voice_style": "warm",
    }


def test_valid_response(valid_response):

    response = MargaretResponse.model_validate(valid_response)

    assert response.emotion == Emotion.HOPEFUL
    assert response.voice_style == VoiceStyle.WARM

    assert response.consent_status == ConsentStatus.DEFERRED


def test_memory_updates(valid_response):

    response = MargaretResponse.model_validate(valid_response)

    assert len(response.memory_updates) == 2

    assert response.memory_updates[0].memory_type == MemoryType.STUDENT_NAME

    assert response.memory_updates[0].value == "Alex"


@pytest.mark.parametrize(
    "behavior",
    ["forceful", "disrespectful"],
)
def test_reject_coercive_consent(
    valid_response,
    behavior,
):

    valid_response["student_behavior"] = behavior
    valid_response["consent_status"] = "granted"

    with pytest.raises(
        ValidationError,
        match="Consent cannot be granted under coercion",
    ):
        MargaretResponse.model_validate(valid_response)


def test_invalid_emotion(valid_response):

    valid_response["emotion"] = "unknown"

    with pytest.raises(ValidationError):
        MargaretResponse.model_validate(valid_response)


def test_empty_response(valid_response):

    valid_response["response_text"] = "   "

    with pytest.raises(ValidationError):
        MargaretResponse.model_validate(valid_response)


def test_invalid_voice_style(valid_response):

    valid_response["voice_style"] = "unknown"

    with pytest.raises(ValidationError):
        MargaretResponse.model_validate(valid_response)


def test_reject_voice_id_override(valid_response):

    valid_response["voice_id"] = "another_voice"

    with pytest.raises(ValidationError):
        MargaretResponse.model_validate(valid_response)


def test_excessive_memory_updates(valid_response):

    valid_response["memory_updates"] = [
        {
            "memory_type": "promise",
            "value": f"Promise {i}",
        }
        for i in range(6)
    ]

    with pytest.raises(ValidationError):
        MargaretResponse.model_validate(valid_response)


def test_response_length_limit(valid_response):

    valid_response["response_text"] = "A" * 501

    with pytest.raises(ValidationError):
        MargaretResponse.model_validate(valid_response)


def test_consent_withdrawal(valid_response):

    valid_response["consent_status"] = "withdrawn"

    valid_response["response_text"] = "Actually, I've changed my mind."

    response = MargaretResponse.model_validate(valid_response)

    assert response.consent_status == ConsentStatus.WITHDRAWN


def test_json_serialization(valid_response):

    response = MargaretResponse.model_validate(valid_response)

    serialized = response.model_dump_json()

    restored = MargaretResponse.model_validate_json(serialized)

    assert restored == response
