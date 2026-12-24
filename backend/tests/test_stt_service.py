import asyncio
import wave
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from groq import APIConnectionError, APIStatusError
from pydantic import SecretStr, ValidationError

from simal.config.configuration import ConfigurationManager
from simal.entity.speech_entity import TranscriptionResult
from simal.exception import (
    AudioValidationError,
    ConfigurationError,
    SpeechToTextError,
)
from simal.services.stt_service import SpeechToTextService
from simal.utils.audio_utils import AudioMetadata, AudioValidator

# ============================================================
# Helper Functions
# ============================================================


def create_wav(
    duration_seconds: float = 1.0,
    sample_rate: int = 16000,
    channels: int = 1,
) -> bytes:
    """Create an in-memory WAV recording for testing."""

    buffer = BytesIO()

    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)

        frames = int(duration_seconds * sample_rate)

        audio.writeframes(b"\x00\x00" * frames * channels)

    return buffer.getvalue()


def create_api_error(status_code: int) -> APIStatusError:
    """Create a simulated Groq API error."""

    request = httpx.Request(
        "POST",
        "https://example.com/transcriptions",
    )

    response = httpx.Response(
        status_code=status_code,
        request=request,
    )

    return APIStatusError(
        "Simulated API error",
        response=response,
        body=None,
    )


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def manager():

    manager = MagicMock(spec=ConfigurationManager)

    manager.logger = MagicMock()

    manager.config = SimpleNamespace(
        audio=SimpleNamespace(
            max_duration_seconds=60,
            max_file_size_mb=10,
            allowed_formats=[
                "wav",
                "mp3",
                "webm",
            ],
        ),
        speech_to_text=SimpleNamespace(
            provider="groq",
            model="whisper-large-v3-turbo",
            language="en",
        ),
    )

    manager.settings = SimpleNamespace(groq_api_key=SecretStr("fake-test-api-key"))

    return manager


@pytest.fixture
def validator(manager):

    return AudioValidator(manager)


@pytest.fixture
def valid_audio():

    return create_wav()


@pytest.fixture
def groq_client():

    with patch("simal.services.stt_service.AsyncGroq") as mock_client:
        client = mock_client.return_value

        client.audio.transcriptions.create = AsyncMock()

        client.close = AsyncMock()

        yield client


@pytest.fixture
def service(manager, groq_client):

    return SpeechToTextService(
        manager=manager,
        timeout_seconds=5.0,
        max_retries=1,
    )


@pytest.fixture
def successful_response():

    return SimpleNamespace(
        text="Good morning Margaret. My name is Alex.",
        language="English",
    )


# ============================================================
# Transcription Entity Tests
# ============================================================


def test_valid_transcription_result():

    result = TranscriptionResult(
        text="Good morning Margaret.",
        provider="groq",
        model="whisper-large-v3-turbo",
        language="en",
        duration_seconds=4.0,
        latency_seconds=0.5,
    )

    assert result.text == "Good morning Margaret."
    assert result.provider == "groq"
    assert result.attempts == 1
    assert result.word_count == 3
    assert result.real_time_factor == 0.125


def test_transcription_whitespace_removed():

    result = TranscriptionResult(
        text="   Hello Margaret.   ",
        provider="groq",
        model="whisper-large-v3-turbo",
        latency_seconds=0.5,
    )

    assert result.text == "Hello Margaret."


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "\n",
        "a" * 2001,
    ],
)
def test_invalid_transcription_text(text):

    with pytest.raises(ValidationError):
        TranscriptionResult(
            text=text,
            provider="groq",
            model="whisper-large-v3-turbo",
            latency_seconds=0.5,
        )


@pytest.mark.parametrize(
    "latency",
    [
        -1,
        float("inf"),
        float("nan"),
    ],
)
def test_invalid_transcription_latency(latency):

    with pytest.raises(ValidationError):
        TranscriptionResult(
            text="Hello",
            provider="groq",
            model="whisper-large-v3-turbo",
            latency_seconds=latency,
        )


@pytest.mark.parametrize(
    "duration",
    [
        0,
        -1,
    ],
)
def test_invalid_transcription_duration(duration):

    with pytest.raises(ValidationError):
        TranscriptionResult(
            text="Hello",
            provider="groq",
            model="whisper-large-v3-turbo",
            latency_seconds=0.5,
            duration_seconds=duration,
        )


def test_missing_duration():

    result = TranscriptionResult(
        text="Hello",
        provider="groq",
        model="whisper-large-v3-turbo",
        latency_seconds=0.5,
    )

    assert result.duration_seconds is None
    assert result.real_time_factor is None


def test_invalid_attempt_count():

    with pytest.raises(ValidationError):
        TranscriptionResult(
            text="Hello",
            provider="groq",
            model="whisper-large-v3-turbo",
            latency_seconds=0.5,
            attempts=0,
        )


def test_transcription_result_immutable():

    result = TranscriptionResult(
        text="Hello",
        provider="groq",
        model="whisper-large-v3-turbo",
        latency_seconds=0.5,
    )

    with pytest.raises(ValidationError):
        result.text = "Changed"


# ============================================================
# Audio Validation Tests
# ============================================================


def test_audio_metadata_size():

    metadata = AudioMetadata(
        audio_format="wav",
        size_bytes=1024 * 1024,
        duration_seconds=2.0,
        sample_rate=16000,
        channels=1,
    )

    assert metadata.size_mb == 1.0


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("recording.wav", "wav"),
        ("recording.mp3", "mp3"),
        ("recording.webm", "webm"),
        ("recording.WAV", "wav"),
        ("recording.MP3", "mp3"),
    ],
)
def test_supported_audio_formats(
    validator,
    filename,
    expected,
):

    assert validator.get_audio_format(filename) == expected


@pytest.mark.parametrize(
    "filename",
    [
        "",
        "   ",
        "recording",
        "recording.txt",
        "recording.exe",
        "recording.mp4",
        None,
        123,
    ],
)
def test_invalid_filename(
    validator,
    filename,
):

    with pytest.raises(AudioValidationError):
        validator.get_audio_format(filename)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        None,
        "audio",
        123,
    ],
)
def test_invalid_audio_content(
    validator,
    content,
):

    with pytest.raises(AudioValidationError):
        validator.validate_size(content)


def test_oversized_audio(validator):

    content = b"\x00" * (10 * 1024 * 1024 + 1)

    with pytest.raises(AudioValidationError):
        validator.validate_size(content)


def test_exact_size_limit(validator):

    content = b"\x00" * (10 * 1024 * 1024)

    validator.validate_size(content)


@pytest.mark.parametrize(
    "filename",
    [
        "fake.wav",
        "fake.mp3",
        "fake.webm",
    ],
)
def test_invalid_audio_header(
    validator,
    filename,
):

    with pytest.raises(AudioValidationError):
        validator.validate(
            audio_bytes=b"Invalid audio content",
            filename=filename,
        )


def test_valid_wav_audio(
    validator,
    valid_audio,
):

    metadata = validator.validate(
        audio_bytes=valid_audio,
        filename="recording.wav",
    )

    assert metadata.audio_format == "wav"
    assert metadata.sample_rate == 16000
    assert metadata.channels == 1
    assert metadata.duration_seconds == pytest.approx(1.0)
    assert metadata.size_bytes == len(valid_audio)


def test_stereo_audio(validator):

    audio = create_wav(channels=2)

    metadata = validator.validate(
        audio_bytes=audio,
        filename="stereo.wav",
    )

    assert metadata.channels == 2
    assert metadata.duration_seconds == pytest.approx(1.0)


def test_duration_limit(validator):

    audio = create_wav(duration_seconds=60)

    metadata = validator.validate(
        audio_bytes=audio,
        filename="recording.wav",
    )

    assert metadata.duration_seconds == pytest.approx(60.0)


def test_excessive_duration(validator):

    audio = create_wav(duration_seconds=61)

    with pytest.raises(AudioValidationError):
        validator.validate(
            audio_bytes=audio,
            filename="recording.wav",
        )


def test_corrupted_audio(validator):

    with pytest.raises(AudioValidationError):
        validator.validate(
            audio_bytes=b"ID3" + b"\x00" * 100,
            filename="corrupted.mp3",
        )


def test_mismatched_extension(
    validator,
    valid_audio,
):

    with pytest.raises(AudioValidationError):
        validator.validate(
            audio_bytes=valid_audio,
            filename="recording.mp3",
        )


# ============================================================
# Service Configuration Tests
# ============================================================


def test_service_initialization(service):

    assert service.provider == "groq"
    assert service.model == "whisper-large-v3-turbo"
    assert service.language == "en"
    assert service.timeout_seconds == 5.0
    assert service.max_retries == 1


def test_missing_api_key(manager):

    manager.settings.groq_api_key = None

    with pytest.raises(ConfigurationError):
        SpeechToTextService(manager)


def test_empty_api_key(manager):

    manager.settings.groq_api_key = SecretStr("   ")

    with pytest.raises(ConfigurationError):
        SpeechToTextService(manager)


def test_missing_model(manager):

    manager.config.speech_to_text.model = None

    with pytest.raises(ConfigurationError):
        SpeechToTextService(manager)


def test_unsupported_provider(manager):

    manager.config.speech_to_text.provider = "unknown"

    with pytest.raises(ConfigurationError):
        SpeechToTextService(manager)


def test_invalid_timeout(manager):

    with pytest.raises(ConfigurationError):
        SpeechToTextService(
            manager,
            timeout_seconds=0,
        )


def test_invalid_retries(manager):

    with pytest.raises(ConfigurationError):
        SpeechToTextService(
            manager,
            max_retries=-1,
        )


# ============================================================
# Successful Transcription Tests
# ============================================================


@pytest.mark.asyncio
async def test_successful_transcription(
    service,
    groq_client,
    valid_audio,
    successful_response,
):

    groq_client.audio.transcriptions.create.return_value = successful_response

    result = await service.transcribe(
        audio_bytes=valid_audio,
        filename="recording.wav",
    )

    assert isinstance(result, TranscriptionResult)
    assert result.text == successful_response.text
    assert result.provider == "groq"
    assert result.language == "English"
    assert result.attempts == 1
    assert result.duration_seconds == pytest.approx(1.0)
    assert result.latency_seconds >= 0
    assert result.word_count == 7

    groq_client.audio.transcriptions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_transcription_request_parameters(
    service,
    groq_client,
    valid_audio,
    successful_response,
):

    groq_client.audio.transcriptions.create.return_value = successful_response

    await service.transcribe(
        audio_bytes=valid_audio,
        filename="student-recording.wav",
    )

    kwargs = groq_client.audio.transcriptions.create.await_args.kwargs

    assert kwargs["model"] == "whisper-large-v3-turbo"
    assert kwargs["language"] == "en"
    assert kwargs["response_format"] == "verbose_json"
    assert kwargs["temperature"] == 0.0
    assert kwargs["file"][0] == "audio.wav"
    assert kwargs["file"][1] == valid_audio


@pytest.mark.asyncio
async def test_missing_detected_language(
    service,
    groq_client,
    valid_audio,
):

    groq_client.audio.transcriptions.create.return_value = SimpleNamespace(
        text="Hello Margaret."
    )

    result = await service.transcribe(
        audio_bytes=valid_audio,
        filename="recording.wav",
    )

    assert result.language == "en"


@pytest.mark.asyncio
async def test_original_filename_not_forwarded(
    service,
    groq_client,
    valid_audio,
    successful_response,
):

    groq_client.audio.transcriptions.create.return_value = successful_response

    await service.transcribe(
        audio_bytes=valid_audio,
        filename="private-student-name.wav",
    )

    kwargs = groq_client.audio.transcriptions.create.await_args.kwargs

    assert kwargs["file"][0] == "audio.wav"


# ============================================================
# Failed Transcription Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        None,
        "a" * 2001,
    ],
)
async def test_invalid_transcription_response(
    service,
    groq_client,
    valid_audio,
    text,
):

    groq_client.audio.transcriptions.create.return_value = SimpleNamespace(
        text=text,
        language="English",
    )

    with pytest.raises(SpeechToTextError) as info:
        await service.transcribe(
            audio_bytes=valid_audio,
            filename="recording.wav",
        )

    assert info.value.provider_status is None
    groq_client.audio.transcriptions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_invalid_audio_prevents_api_call(
    service,
    groq_client,
):

    with pytest.raises(AudioValidationError):
        await service.transcribe(
            audio_bytes=b"Invalid audio",
            filename="recording.mp3",
        )

    groq_client.audio.transcriptions.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_audio_prevents_api_call(
    service,
    groq_client,
):

    with pytest.raises(AudioValidationError):
        await service.transcribe(
            audio_bytes=b"",
            filename="recording.wav",
        )

    groq_client.audio.transcriptions.create.assert_not_awaited()


# ============================================================
# Retry and Network Failure Tests
# ============================================================


@pytest.mark.asyncio
async def test_retry_after_timeout(
    service,
    groq_client,
    valid_audio,
    successful_response,
):

    groq_client.audio.transcriptions.create.side_effect = [
        TimeoutError(),
        successful_response,
    ]

    with patch(
        "simal.services.stt_service.asyncio.sleep",
        new_callable=AsyncMock,
    ) as sleep:
        result = await service.transcribe(
            audio_bytes=valid_audio,
            filename="recording.wav",
        )

    assert result.attempts == 2

    assert groq_client.audio.transcriptions.create.await_count == 2

    sleep.assert_awaited_once_with(1)


@pytest.mark.asyncio
async def test_connection_failure_recovery(
    service,
    groq_client,
    valid_audio,
    successful_response,
):

    error = APIConnectionError(
        request=httpx.Request(
            "POST",
            "https://example.com/transcriptions",
        )
    )

    groq_client.audio.transcriptions.create.side_effect = [
        error,
        successful_response,
    ]

    with patch(
        "simal.services.stt_service.asyncio.sleep",
        new_callable=AsyncMock,
    ):
        result = await service.transcribe(
            audio_bytes=valid_audio,
            filename="recording.wav",
        )

    assert result.attempts == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code",
    [
        408,
        429,
        500,
        502,
        503,
        504,
    ],
)
async def test_retryable_api_errors(
    service,
    groq_client,
    valid_audio,
    successful_response,
    status_code,
):

    groq_client.audio.transcriptions.create.side_effect = [
        create_api_error(status_code),
        successful_response,
    ]

    with patch(
        "simal.services.stt_service.asyncio.sleep",
        new_callable=AsyncMock,
    ):
        result = await service.transcribe(
            audio_bytes=valid_audio,
            filename="recording.wav",
        )

    assert result.attempts == 2

    assert groq_client.audio.transcriptions.create.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code",
    [
        400,
        401,
        403,
        404,
        413,
        422,
    ],
)
async def test_non_retryable_api_errors(
    service,
    groq_client,
    valid_audio,
    status_code,
):

    groq_client.audio.transcriptions.create.side_effect = create_api_error(status_code)

    with pytest.raises(SpeechToTextError) as info:
        await service.transcribe(
            audio_bytes=valid_audio,
            filename="recording.wav",
        )

    assert info.value.provider_status == status_code
    groq_client.audio.transcriptions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_retry_exhaustion(
    service,
    groq_client,
    valid_audio,
):

    groq_client.audio.transcriptions.create.side_effect = TimeoutError()

    with patch(
        "simal.services.stt_service.asyncio.sleep",
        new_callable=AsyncMock,
    ):
        with pytest.raises(
            SpeechToTextError,
            match="failed after 2 attempts",
        ):
            await service.transcribe(
                audio_bytes=valid_audio,
                filename="recording.wav",
            )

    assert groq_client.audio.transcriptions.create.await_count == 2


@pytest.mark.asyncio
async def test_task_cancellation_propagates(
    service,
    groq_client,
    valid_audio,
):

    groq_client.audio.transcriptions.create.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await service.transcribe(
            audio_bytes=valid_audio,
            filename="recording.wav",
        )

    groq_client.audio.transcriptions.create.assert_awaited_once()


# ============================================================
# Resource Management Tests
# ============================================================


@pytest.mark.asyncio
async def test_service_close(
    service,
    groq_client,
):

    await service.close()

    groq_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_multiple_close_calls(
    service,
    groq_client,
):

    await service.close()
    await service.close()
    await service.close()

    groq_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_closed_service_rejects_requests(
    service,
    groq_client,
    valid_audio,
):

    await service.close()

    with pytest.raises(
        SpeechToTextError,
        match="closed",
    ):
        await service.transcribe(
            audio_bytes=valid_audio,
            filename="recording.wav",
        )

    groq_client.audio.transcriptions.create.assert_not_awaited()


# ============================================================
# Privacy Tests
# ============================================================


@pytest.mark.asyncio
async def test_transcript_not_logged(
    service,
    manager,
    groq_client,
    valid_audio,
):

    private_text = "Private fictional conversation content"

    groq_client.audio.transcriptions.create.return_value = SimpleNamespace(
        text=private_text,
        language="English",
    )

    await service.transcribe(
        audio_bytes=valid_audio,
        filename="private-recording.wav",
    )

    logs = str(manager.logger.mock_calls)

    assert private_text not in logs
    assert "private-recording.wav" not in logs
    assert "fake-test-api-key" not in logs
