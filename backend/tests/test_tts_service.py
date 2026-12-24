import asyncio
import base64
import wave
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import Emotion, VoiceStyle
from simal.entity.tts_entity import (
    SpeechFallbackReason,
    SpeechGenerationResult,
    SpeechGenerationStatus,
)
from simal.exception import ConfigurationError, TextToSpeechError
from simal.prompts.voice_prompt import (
    BASE_VOICE_PROMPT,
    EMOTION_PROMPTS,
    VOICE_STYLE_PROMPTS,
    build_voice_prompt,
)
from simal.services.tts_service import TextToSpeechService

# ============================================================
# Helper Functions
# ============================================================


def create_wav(
    duration: float = 1.0,
    sample_rate: int = 24000,
) -> bytes:
    """Generate an in-memory WAV file for testing."""

    buffer = BytesIO()

    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)

        frames = int(duration * sample_rate)

        audio.writeframes(b"\x00\x00" * frames)

    return buffer.getvalue()


def create_response(audio_bytes: bytes):

    return SimpleNamespace(
        output_audio=SimpleNamespace(data=base64.b64encode(audio_bytes).decode("ascii"))
    )


def create_result(**overrides):

    values = {
        "text": "Good morning Alex.",
        "model": "gemini-3.8-flash-tts",
        "emotion": Emotion("calm"),
        "voice_style": VoiceStyle("natural"),
        "status": SpeechGenerationStatus.SUCCESS,
        "audio_bytes": create_wav(),
        "audio_format": "wav",
        "duration_seconds": 1.0,
        "latency_seconds": 0.5,
        "attempts": 1,
    }

    values.update(overrides)

    return SpeechGenerationResult(**values)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def manager():

    manager = MagicMock(spec=ConfigurationManager)

    manager.logger = MagicMock()

    manager.config = SimpleNamespace(
        text_to_speech=SimpleNamespace(
            provider="google",
            voice_id="Gacrux",
            voice_gender="female",
            allow_voice_switching=False,
            allow_system_voice_fallback=False,
            fallback_mode="text_only",
        ),
        audio=SimpleNamespace(
            max_duration_seconds=60,
            max_file_size_mb=10,
            allowed_formats=[
                "wav",
                "mp3",
                "webm",
            ],
        ),
    )

    manager.params = SimpleNamespace(
        tts=SimpleNamespace(
            enabled=True,
            development_mode=False,
            model="gemini-3.8-flash-tts",
            timeout_seconds=20.0,
            rate_limit_cooldown_seconds=60,
        )
    )

    manager.settings = SimpleNamespace(
        gemini_api_key=SecretStr("fake-test-api-key"),
    )

    manager.get_voice_id.return_value = "Gacrux"

    return manager


@pytest.fixture
def gemini_client():

    with patch("simal.services.tts_service.genai.Client") as mock_client:
        client = mock_client.return_value

        client.aio.interactions.create = AsyncMock()

        client.aio.aclose = AsyncMock()

        client.close = MagicMock()

        yield client


@pytest.fixture
def service(manager, gemini_client):

    return TextToSpeechService(
        manager=manager,
        timeout_seconds=5.0,
    )


@pytest.fixture
def valid_audio():

    return create_wav()


@pytest.fixture
def speech_input():

    return {
        "text": "Good morning Alex.",
        "emotion": Emotion("calm"),
        "voice_style": VoiceStyle("natural"),
    }


# ============================================================
# Speech Entity Tests
# ============================================================


def test_successful_speech_result():

    result = create_result()

    assert result.has_audio is True
    assert result.is_fallback is False
    assert result.voice_id == "Gacrux"
    assert result.voice_gender == "female"
    assert result.real_time_factor == 0.5
    assert result.audio_size_bytes > 0
    assert result.audio_size_kb > 0


def test_text_only_result():

    result = create_result(
        status=SpeechGenerationStatus.TEXT_ONLY,
        audio_bytes=None,
        audio_format=None,
        duration_seconds=None,
        fallback_reason=SpeechFallbackReason.TIMEOUT,
    )

    assert result.has_audio is False
    assert result.is_fallback is True
    assert result.audio_size_bytes == 0
    assert result.real_time_factor is None


@pytest.mark.parametrize(
    "voice",
    [
        "Kore",
        "Puck",
        "Charon",
        "Unknown",
        "",
    ],
)
def test_alternative_voice_rejected(voice):

    with pytest.raises(ValidationError):
        create_result(voice_id=voice)


@pytest.mark.parametrize(
    "gender",
    [
        "male",
        "unknown",
        "",
    ],
)
def test_invalid_gender_rejected(gender):

    with pytest.raises(ValidationError):
        create_result(voice_gender=gender)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "a" * 501,
    ],
)
def test_invalid_speech_text(text):

    with pytest.raises(ValidationError):
        create_result(text=text)


def test_success_requires_audio():

    with pytest.raises(ValidationError):
        create_result(audio_bytes=None)


def test_success_requires_duration():

    with pytest.raises(ValidationError):
        create_result(duration_seconds=None)


def test_success_requires_audio_format():

    with pytest.raises(ValidationError):
        create_result(audio_format=None)


def test_invalid_audio_header():

    with pytest.raises(ValidationError):
        create_result(audio_bytes=b"Invalid audio")


def test_success_rejects_fallback_reason():

    with pytest.raises(ValidationError):
        create_result(fallback_reason=SpeechFallbackReason.TIMEOUT)


def test_fallback_requires_reason():

    with pytest.raises(ValidationError):
        create_result(
            status=SpeechGenerationStatus.TEXT_ONLY,
            audio_bytes=None,
            audio_format=None,
            duration_seconds=None,
        )


def test_fallback_rejects_audio():

    with pytest.raises(ValidationError):
        create_result(
            status=SpeechGenerationStatus.TEXT_ONLY,
            fallback_reason=SpeechFallbackReason.TIMEOUT,
        )


def test_audio_excluded_from_serialization():

    result = create_result()

    assert "audio_bytes" not in result.model_dump()
    assert "audio_bytes" not in result.model_dump_json()
    assert "audio_bytes" not in repr(result)


def test_result_immutable():

    result = create_result()

    with pytest.raises(ValidationError):
        result.voice_id = "Kore"


# ============================================================
# Emotional Voice Prompt Tests
# ============================================================


@pytest.mark.parametrize("emotion", list(Emotion))
@pytest.mark.parametrize("voice_style", list(VoiceStyle))
def test_all_emotional_voice_combinations(
    emotion,
    voice_style,
):

    prompt = build_voice_prompt(
        emotion=emotion,
        voice_style=voice_style,
    )

    assert isinstance(prompt, str)

    assert BASE_VOICE_PROMPT in prompt

    assert EMOTION_PROMPTS[emotion.value] in prompt

    assert VOICE_STYLE_PROMPTS[voice_style.value] in prompt

    assert "Margaret Wilson" in prompt

    assert "82-year-old" in prompt

    assert "feminine" in prompt

    assert "British" in prompt


def test_all_emotions_supported():

    assert {emotion.value for emotion in Emotion} == set(EMOTION_PROMPTS)


def test_all_voice_styles_supported():

    assert {style.value for style in VoiceStyle} == set(VOICE_STYLE_PROMPTS)


def test_invalid_emotion_prompt():

    with pytest.raises(ValueError):
        build_voice_prompt(
            emotion="unknown",
            voice_style=VoiceStyle("natural"),
        )


def test_invalid_voice_style_prompt():

    with pytest.raises(ValueError):
        build_voice_prompt(
            emotion=Emotion("calm"),
            voice_style="unknown",
        )


# ============================================================
# Service Configuration Tests
# ============================================================


def test_service_initialization(service):

    assert service.voice_id == "Gacrux"
    assert service.provider == "google"
    assert service.model == "gemini-3.8-flash-tts"
    assert service.timeout_seconds == 5.0


def test_missing_gemini_key(manager):

    manager.settings.gemini_api_key = None

    with pytest.raises(ConfigurationError):
        TextToSpeechService(manager)


def test_empty_gemini_key(manager):

    manager.settings.gemini_api_key = SecretStr("  ")

    with pytest.raises(ConfigurationError):
        TextToSpeechService(manager)


def test_wrong_voice(manager):

    manager.get_voice_id.return_value = "Puck"

    with pytest.raises(ConfigurationError):
        TextToSpeechService(manager)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", "unknown"),
        ("voice_gender", "male"),
        ("allow_voice_switching", True),
        ("allow_system_voice_fallback", True),
        ("fallback_mode", "system_voice"),
    ],
)
def test_invalid_voice_configuration(
    manager,
    field,
    value,
):

    setattr(
        manager.config.text_to_speech,
        field,
        value,
    )

    with pytest.raises(ConfigurationError):
        TextToSpeechService(manager)


def test_invalid_timeout(manager):

    with pytest.raises(ConfigurationError):
        TextToSpeechService(
            manager,
            timeout_seconds=0,
        )


# ============================================================
# Successful Generation Tests
# ============================================================


@pytest.mark.asyncio
async def test_successful_generation(
    service,
    gemini_client,
    valid_audio,
    speech_input,
):

    gemini_client.aio.interactions.create.return_value = create_response(valid_audio)

    result = await service.generate_speech(**speech_input)

    assert result.has_audio is True
    assert result.is_fallback is False
    assert result.audio_bytes == valid_audio
    assert result.voice_id == "Gacrux"
    assert result.duration_seconds == pytest.approx(1.0)
    assert result.latency_seconds >= 0

    gemini_client.aio.interactions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_fixed_voice_request(
    service,
    gemini_client,
    valid_audio,
    speech_input,
):

    gemini_client.aio.interactions.create.return_value = create_response(valid_audio)

    await service.generate_speech(**speech_input)

    kwargs = gemini_client.aio.interactions.create.await_args.kwargs

    assert kwargs["generation_config"] == {"speech_config": [{"voice": "Gacrux"}]}

    assert kwargs["store"] is False

    assert kwargs["response_format"] == {"type": "audio"}

    assert kwargs["model"] == service.model


@pytest.mark.asyncio
async def test_original_dialogue_preserved(
    service,
    gemini_client,
    valid_audio,
    speech_input,
):

    gemini_client.aio.interactions.create.return_value = create_response(valid_audio)

    result = await service.generate_speech(**speech_input)

    kwargs = gemini_client.aio.interactions.create.await_args.kwargs

    content = kwargs["input"][0]["content"][0]

    assert content["text"] == speech_input["text"]

    assert result.text == speech_input["text"]

    assert content["annotations"][0]["type"] == ("speech_metadata")


@pytest.mark.asyncio
@pytest.mark.parametrize("emotion", list(Emotion))
async def test_voice_identity_across_emotions(
    service,
    gemini_client,
    valid_audio,
    emotion,
):

    gemini_client.aio.interactions.create.return_value = create_response(valid_audio)

    result = await service.generate_speech(
        text="Good morning Alex.",
        emotion=emotion,
        voice_style=VoiceStyle("natural"),
    )

    assert result.has_audio is True

    assert result.voice_id == "Gacrux"

    assert result.emotion == emotion

    kwargs = gemini_client.aio.interactions.create.await_args.kwargs

    assert kwargs["generation_config"]["speech_config"][0]["voice"] == "Gacrux"


# ============================================================
# Invalid Input Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        None,
        123,
        "a" * 501,
    ],
)
async def test_invalid_input_blocks_api(
    service,
    gemini_client,
    text,
):

    with pytest.raises(TextToSpeechError):
        await service.generate_speech(
            text=text,
            emotion=Emotion("calm"),
            voice_style=VoiceStyle("natural"),
        )

    gemini_client.aio.interactions.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_emotion_blocks_api(
    service,
    gemini_client,
):

    with pytest.raises(TextToSpeechError):
        await service.generate_speech(
            text="Hello.",
            emotion="unknown",
            voice_style=VoiceStyle("natural"),
        )

    gemini_client.aio.interactions.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_style_blocks_api(
    service,
    gemini_client,
):

    with pytest.raises(TextToSpeechError):
        await service.generate_speech(
            text="Hello.",
            emotion=Emotion("calm"),
            voice_style="unknown",
        )

    gemini_client.aio.interactions.create.assert_not_awaited()


# ============================================================
# Fallback Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (
            TimeoutError(),
            SpeechFallbackReason.TIMEOUT,
        ),
        (
            httpx.ReadTimeout("Simulated timeout"),
            SpeechFallbackReason.TIMEOUT,
        ),
        (
            httpx.ConnectError("Network unavailable"),
            SpeechFallbackReason.NETWORK_ERROR,
        ),
        (
            RuntimeError("Simulated provider failure"),
            SpeechFallbackReason.GENERATION_FAILED,
        ),
    ],
)
async def test_generation_fallback(
    service,
    gemini_client,
    speech_input,
    error,
    reason,
):

    gemini_client.aio.interactions.create.side_effect = error

    result = await service.generate_speech(**speech_input)

    assert result.is_fallback is True
    assert result.has_audio is False
    assert result.audio_bytes is None
    assert result.text == speech_input["text"]
    assert result.fallback_reason == reason
    assert result.voice_id == "Gacrux"

    gemini_client.aio.interactions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_actual_async_timeout(
    service,
    gemini_client,
    speech_input,
):

    async def slow_generation(**kwargs):

        await asyncio.sleep(1)

    service.timeout_seconds = 0.01

    gemini_client.aio.interactions.create.side_effect = slow_generation

    result = await service.generate_speech(**speech_input)

    assert result.is_fallback is True

    assert result.fallback_reason == (SpeechFallbackReason.TIMEOUT)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(output_audio=None),
        SimpleNamespace(),
        SimpleNamespace(output_audio=SimpleNamespace(data="")),
    ],
)
async def test_empty_audio_fallback(
    service,
    gemini_client,
    speech_input,
    response,
):

    gemini_client.aio.interactions.create.return_value = response

    result = await service.generate_speech(**speech_input)

    assert result.is_fallback is True

    assert result.fallback_reason == (SpeechFallbackReason.EMPTY_AUDIO)


@pytest.mark.asyncio
async def test_invalid_base64_fallback(
    service,
    gemini_client,
    speech_input,
):

    gemini_client.aio.interactions.create.return_value = SimpleNamespace(
        output_audio=SimpleNamespace(data="%%%invalid-base64%%%")
    )

    result = await service.generate_speech(**speech_input)

    assert result.is_fallback is True

    assert result.fallback_reason == (SpeechFallbackReason.INVALID_AUDIO)


@pytest.mark.asyncio
async def test_corrupted_audio_fallback(
    service,
    gemini_client,
    speech_input,
):

    gemini_client.aio.interactions.create.return_value = create_response(
        b"Corrupted audio"
    )

    result = await service.generate_speech(**speech_input)

    assert result.is_fallback is True

    assert result.fallback_reason == (SpeechFallbackReason.INVALID_AUDIO)


@pytest.mark.asyncio
async def test_excessive_audio_duration(
    service,
    gemini_client,
    speech_input,
):

    audio_bytes = create_wav(duration=61)

    gemini_client.aio.interactions.create.return_value = create_response(audio_bytes)

    result = await service.generate_speech(**speech_input)

    assert result.is_fallback is True

    assert result.fallback_reason == (SpeechFallbackReason.INVALID_AUDIO)


@pytest.mark.asyncio
async def test_cancellation_propagates(
    service,
    gemini_client,
    speech_input,
):

    gemini_client.aio.interactions.create.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await service.generate_speech(**speech_input)


# ============================================================
# Privacy and Resource Management
# ============================================================


@pytest.mark.asyncio
async def test_dialogue_not_logged(
    service,
    manager,
    gemini_client,
    valid_audio,
):

    private_text = "Private fictional dialogue for testing"

    gemini_client.aio.interactions.create.return_value = create_response(valid_audio)

    await service.generate_speech(
        text=private_text,
        emotion=Emotion("calm"),
        voice_style=VoiceStyle("natural"),
    )

    logs = str(manager.logger.mock_calls)

    assert private_text not in logs

    assert "fake-test-api-key" not in logs


@pytest.mark.asyncio
async def test_service_close(
    service,
    gemini_client,
):

    await service.close()

    gemini_client.aio.aclose.assert_awaited_once()

    gemini_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_repeated_close(
    service,
    gemini_client,
):

    await service.close()
    await service.close()

    gemini_client.aio.aclose.assert_awaited_once()

    gemini_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_closed_service_rejects_requests(
    service,
    gemini_client,
    speech_input,
):

    await service.close()

    with pytest.raises(
        TextToSpeechError,
        match="closed",
    ):
        await service.generate_speech(**speech_input)

    gemini_client.aio.interactions.create.assert_not_awaited()


# ============================================================
# TTS Reliability Tests
# ============================================================


@pytest.mark.asyncio
async def test_tts_development_mode(manager, gemini_client):

    manager.params.tts.development_mode = True

    service = TextToSpeechService(manager)

    try:
        result = await service.generate_speech(
            text="Good morning Alex.",
            emotion=Emotion("calm"),
            voice_style=VoiceStyle("natural"),
        )

        assert result.is_fallback
        assert not result.has_audio
        assert result.attempts == 0
        assert result.text == "Good morning Alex."
        assert result.fallback_reason == SpeechFallbackReason.DEVELOPMENT_MODE

        gemini_client.aio.interactions.create.assert_not_awaited()

    finally:
        await service.close()


@pytest.mark.asyncio
async def test_tts_disabled(manager, gemini_client):

    manager.params.tts.enabled = False

    service = TextToSpeechService(manager)

    try:
        result = await service.generate_speech(
            text="I would like my tea.",
            emotion=Emotion("calm"),
            voice_style=VoiceStyle("natural"),
        )

        assert result.is_fallback
        assert result.attempts == 0
        assert result.fallback_reason == SpeechFallbackReason.DISABLED

        gemini_client.aio.interactions.create.assert_not_awaited()

    finally:
        await service.close()


@pytest.mark.asyncio
async def test_tts_rate_limit_detection(service, gemini_client):

    error = RuntimeError("Rate limit exceeded")
    error.status_code = 429

    gemini_client.aio.interactions.create.side_effect = error

    result = await service.generate_speech(
        text="Please give me a moment.",
        emotion=Emotion("calm"),
        voice_style=VoiceStyle("natural"),
    )

    assert result.is_fallback
    assert result.fallback_reason == SpeechFallbackReason.RATE_LIMITED
    assert result.attempts == 1
    assert result.audio_bytes is None
    assert result.text == "Please give me a moment."
    assert service.cooldown_remaining > 0

    gemini_client.aio.interactions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_tts_cooldown_prevents_requests(service, gemini_client):

    error = RuntimeError("Rate limit exceeded")
    error.status_code = 429

    gemini_client.aio.interactions.create.side_effect = error

    arguments = {
        "text": "Thank you, dear.",
        "emotion": Emotion("calm"),
        "voice_style": VoiceStyle("natural"),
    }

    first = await service.generate_speech(**arguments)
    second = await service.generate_speech(**arguments)
    third = await service.generate_speech(**arguments)

    assert first.fallback_reason == SpeechFallbackReason.RATE_LIMITED

    assert second.fallback_reason == SpeechFallbackReason.COOLDOWN_ACTIVE
    assert third.fallback_reason == SpeechFallbackReason.COOLDOWN_ACTIVE

    assert second.attempts == 0
    assert third.attempts == 0

    assert gemini_client.aio.interactions.create.await_count == 1


@pytest.mark.asyncio
async def test_tts_cooldown_recovery(
    service,
    gemini_client,
    valid_audio,
):

    error = RuntimeError("Rate limit exceeded")
    error.status_code = 429

    gemini_client.aio.interactions.create.side_effect = [
        error,
        create_response(valid_audio),
    ]

    arguments = {
        "text": "I feel much better now.",
        "emotion": Emotion("calm"),
        "voice_style": VoiceStyle("natural"),
    }

    first = await service.generate_speech(**arguments)

    assert first.fallback_reason == SpeechFallbackReason.RATE_LIMITED

    # Simulate cooldown expiry without waiting 60 seconds.

    service._cooldown_until = 0.0

    second = await service.generate_speech(**arguments)

    assert second.has_audio
    assert not second.is_fallback
    assert second.fallback_reason is None
    assert second.voice_id == "Gacrux"

    assert gemini_client.aio.interactions.create.await_count == 2


@pytest.mark.asyncio
async def test_tts_retry_after_respected(service, gemini_client):

    error = RuntimeError("Rate limit exceeded")
    error.status_code = 429
    error.response = SimpleNamespace(
        headers={"Retry-After": "120"},
    )

    gemini_client.aio.interactions.create.side_effect = error

    result = await service.generate_speech(
        text="May I finish my tea?",
        emotion=Emotion("calm"),
        voice_style=VoiceStyle("natural"),
    )

    assert result.fallback_reason == SpeechFallbackReason.RATE_LIMITED

    assert 115 < service.cooldown_remaining <= 120


@pytest.mark.asyncio
async def test_development_mode_without_api_key(manager, gemini_client):

    manager.params.tts.development_mode = True

    manager.settings.gemini_api_key = None

    service = TextToSpeechService(manager)

    try:
        result = await service.generate_speech(
            text="Good morning.",
            emotion=Emotion("calm"),
            voice_style=VoiceStyle("natural"),
        )

        assert result.fallback_reason == SpeechFallbackReason.DEVELOPMENT_MODE
        assert result.attempts == 0
        assert service.client is None

        gemini_client.aio.interactions.create.assert_not_awaited()

    finally:
        await service.close()


def test_successful_generation_requires_attempt():

    with pytest.raises(ValidationError):
        create_result(attempts=0)


def test_skipped_generation_requires_zero_attempts():

    with pytest.raises(ValidationError):
        create_result(
            status=SpeechGenerationStatus.TEXT_ONLY,
            audio_bytes=None,
            audio_format=None,
            duration_seconds=None,
            attempts=1,
            fallback_reason=SpeechFallbackReason.DEVELOPMENT_MODE,
        )
