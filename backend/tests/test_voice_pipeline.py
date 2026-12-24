import asyncio
import wave
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from simal.components.safety_engine import SafetyEngine
from simal.components.session_manager import SessionManager
from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import (
    Emotion,
    MargaretResponse,
    VoiceStyle,
)
from simal.entity.llm_entity import TokenUsage
from simal.entity.persona_entity import PersonaResult
from simal.entity.simulation_entity import (
    ResponseSource,
    SimulationStatus,
)
from simal.entity.speech_entity import TranscriptionResult
from simal.entity.tts_entity import (
    SpeechFallbackReason,
    SpeechGenerationResult,
    SpeechGenerationStatus,
)
from simal.entity.voice_entity import VoiceInputType
from simal.exception import (
    AudioValidationError,
    SessionError,
    SpeechToTextError,
)
from simal.pipeline.simulation_pipeline import SimulationPipeline
from simal.pipeline.voice_pipeline import VoiceConversationPipeline

# ============================================================
# Helper Functions
# ============================================================


def create_wav() -> bytes:
    """Create an in-memory WAV recording."""

    buffer = BytesIO()

    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(b"\x00\x00" * 24000)

    return buffer.getvalue()


def create_transcription(
    text: str = "Good morning Margaret.",
) -> TranscriptionResult:

    return TranscriptionResult(
        text=text,
        provider="groq",
        model="whisper-large-v3-turbo",
        language="English",
        duration_seconds=3.0,
        latency_seconds=0.4,
        attempts=1,
    )


def create_persona_result() -> PersonaResult:

    response = MargaretResponse(
        response_text="Good morning Alex.",
        emotion="calm",
        student_behavior="polite",
        consent_status="undecided",
        expressed_concerns=[],
        memory_updates=[],
        voice_style="natural",
    )

    return PersonaResult(
        response=response,
        model="gemini-3.1-flash-lite",
        latency_seconds=1.0,
        token_usage=TokenUsage(
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
        ),
        attempts=1,
    )


def create_speech_result() -> SpeechGenerationResult:

    return SpeechGenerationResult(
        text="Good morning Alex.",
        model="gemini-3.8-flash-tts",
        emotion=Emotion("calm"),
        voice_style=VoiceStyle("natural"),
        status=SpeechGenerationStatus.SUCCESS,
        audio_bytes=create_wav(),
        audio_format="wav",
        duration_seconds=1.0,
        latency_seconds=0.8,
        attempts=1,
    )


def create_fallback_result() -> SpeechGenerationResult:

    return SpeechGenerationResult(
        text="Good morning Alex.",
        model="gemini-3.8-flash-tts",
        emotion=Emotion("calm"),
        voice_style=VoiceStyle("natural"),
        status=SpeechGenerationStatus.TEXT_ONLY,
        fallback_reason=SpeechFallbackReason.TIMEOUT,
        latency_seconds=5.0,
        attempts=1,
    )


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def components():

    manager = ConfigurationManager()

    sessions = SessionManager(manager)

    session = sessions.create_session(seed=42)

    safety = SafetyEngine(manager)

    conversation = MagicMock()

    conversation.process_message = AsyncMock(return_value=create_persona_result())

    simulation = SimulationPipeline(
        manager=manager,
        conversation_pipeline=conversation,
        safety_engine=safety,
        session_manager=sessions,
    )

    stt = MagicMock()

    stt.transcribe = AsyncMock(return_value=create_transcription())

    tts = MagicMock()

    tts.generate_speech = AsyncMock(return_value=create_speech_result())

    pipeline = VoiceConversationPipeline(
        manager=manager,
        simulation_pipeline=simulation,
        stt_service=stt,
        tts_service=tts,
    )

    try:
        yield SimpleNamespace(
            manager=manager,
            sessions=sessions,
            session=session,
            safety=safety,
            conversation=conversation,
            simulation=simulation,
            stt=stt,
            tts=tts,
            pipeline=pipeline,
        )

    finally:
        sessions.close_all_sessions()


# ============================================================
# Pipeline Initialization
# ============================================================


def test_pipeline_initialization(components):

    assert components.pipeline.stt_service is components.stt

    assert components.pipeline.tts_service is components.tts

    assert components.pipeline.simulation_pipeline is components.simulation

    assert components.pipeline.session_manager is components.sessions


# ============================================================
# Text Conversation
# ============================================================


@pytest.mark.asyncio
async def test_successful_text_conversation(components):

    result = await components.pipeline.process_text(
        session_id=components.session.session_id,
        student_message="Good morning Margaret.",
    )

    assert result.input_type == VoiceInputType.TEXT

    assert result.response_source == ResponseSource.MARGARET

    assert result.response_text == "Good morning Alex."

    assert result.has_audio is True

    assert result.is_fallback is False

    assert result.transcription is None

    assert result.audio_bytes is not None

    assert result.total_latency_seconds >= 0

    components.stt.transcribe.assert_not_awaited()

    components.conversation.process_message.assert_awaited_once()

    components.tts.generate_speech.assert_awaited_once()


@pytest.mark.asyncio
async def test_text_input_skips_stt(components):

    await components.pipeline.process_text(
        session_id=components.session.session_id,
        student_message="Good morning Margaret.",
    )

    components.stt.transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_emotional_delivery_preserved(components):

    result = await components.pipeline.process_text(
        session_id=components.session.session_id,
        student_message="Good morning Margaret.",
    )

    assert result.speech.emotion == Emotion("calm")

    assert result.speech.voice_style == VoiceStyle("natural")

    assert result.speech.voice_id == "Gacrux"

    components.tts.generate_speech.assert_awaited_once_with(
        text="Good morning Alex.",
        emotion=Emotion("calm"),
        voice_style=VoiceStyle("natural"),
    )


# ============================================================
# Audio Conversation
# ============================================================


@pytest.mark.asyncio
async def test_successful_audio_conversation(components):

    audio = create_wav()

    result = await components.pipeline.process_audio(
        session_id=components.session.session_id,
        audio_bytes=audio,
        filename="student.wav",
    )

    assert result.input_type == VoiceInputType.AUDIO

    assert result.has_audio is True

    assert result.transcription is not None

    assert result.transcription.text == "Good morning Margaret."

    assert result.response_text == "Good morning Alex."

    assert result.stt_latency_seconds == 0.4

    assert result.tts_latency_seconds == 0.8

    components.stt.transcribe.assert_awaited_once_with(
        audio_bytes=audio,
        filename="student.wav",
    )

    components.conversation.process_message.assert_awaited_once_with(
        session_id=components.session.session_id,
        student_message="Good morning Margaret.",
    )

    components.tts.generate_speech.assert_awaited_once()


@pytest.mark.asyncio
async def test_audio_session_identity(components):

    result = await components.pipeline.process_audio(
        session_id=components.session.session_id,
        audio_bytes=create_wav(),
        filename="student.wav",
    )

    assert result.session_id == components.session.session_id

    assert result.is_system_response is False

    assert result.requires_trainer is False


# ============================================================
# Speech Recognition Failures
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        AudioValidationError("Invalid audio"),
        SpeechToTextError("Recognition failed"),
    ],
)
async def test_stt_failure_blocks_conversation(
    components,
    error,
):

    components.stt.transcribe.side_effect = error

    with pytest.raises(type(error)):
        await components.pipeline.process_audio(
            session_id=components.session.session_id,
            audio_bytes=b"invalid",
            filename="student.wav",
        )

    components.conversation.process_message.assert_not_awaited()

    components.tts.generate_speech.assert_not_awaited()

    assert components.session.memory_manager.memory.current_turn == 0


# ============================================================
# Text-Only Fallback
# ============================================================


@pytest.mark.asyncio
async def test_text_only_fallback(components):

    components.tts.generate_speech.return_value = create_fallback_result()

    result = await components.pipeline.process_text(
        session_id=components.session.session_id,
        student_message="Good morning Margaret.",
    )

    assert result.is_fallback is True

    assert result.has_audio is False

    assert result.audio_bytes is None

    assert result.response_text == "Good morning Alex."

    assert result.speech.fallback_reason == (SpeechFallbackReason.TIMEOUT)

    assert result.speech.voice_id == "Gacrux"


@pytest.mark.asyncio
async def test_audio_input_with_tts_fallback(components):

    components.tts.generate_speech.return_value = create_fallback_result()

    result = await components.pipeline.process_audio(
        session_id=components.session.session_id,
        audio_bytes=create_wav(),
        filename="student.wav",
    )

    assert result.is_fallback is True

    assert result.transcription is not None

    assert result.has_audio is False

    assert result.response_text == "Good morning Alex."


# ============================================================
# Safety Integration
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "I'm having a panic attack.",
        "This is too much for me.",
        "I am too upset to continue.",
        "This is triggering me.",
        "I need to speak to my trainer.",
    ],
)
async def test_distress_blocks_voice_generation(
    components,
    message,
):

    result = await components.pipeline.process_text(
        session_id=components.session.session_id,
        student_message=message,
    )

    assert result.is_system_response is True

    assert result.requires_trainer is True

    assert result.has_audio is False

    assert result.speech is None

    assert result.simulation.status == SimulationStatus.PAUSED

    assert components.session.is_paused is True

    components.conversation.process_message.assert_not_awaited()

    components.tts.generate_speech.assert_not_awaited()


@pytest.mark.asyncio
async def test_audio_distress_intervention(components):

    components.stt.transcribe.return_value = create_transcription(
        "I'm having a panic attack."
    )

    result = await components.pipeline.process_audio(
        session_id=components.session.session_id,
        audio_bytes=create_wav(),
        filename="student.wav",
    )

    assert result.is_system_response is True

    assert result.requires_trainer is True

    assert result.transcription is None

    assert result.speech is None

    assert result.has_audio is False

    assert components.session.is_paused is True

    assert components.session.memory_manager.memory.current_turn == 0

    assert len(components.session.memory_manager.memory.memories) == 0

    components.stt.transcribe.assert_awaited_once()

    components.conversation.process_message.assert_not_awaited()

    components.tts.generate_speech.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "I am in immediate danger.",
        "I need emergency help.",
        "I might hurt myself.",
    ],
)
async def test_critical_safety_blocks_persona(
    components,
    message,
):

    result = await components.pipeline.process_text(
        session_id=components.session.session_id,
        student_message=message,
    )

    assert result.is_system_response is True

    assert result.requires_trainer is True

    assert result.has_audio is False

    assert result.speech is None

    components.conversation.process_message.assert_not_awaited()

    components.tts.generate_speech.assert_not_awaited()


# ============================================================
# Manual Session Controls
# ============================================================


@pytest.mark.asyncio
async def test_manual_pause(components):

    result = await components.pipeline.process_text(
        session_id=components.session.session_id,
        student_message="Pause the simulation.",
    )

    assert result.is_system_response is True

    assert result.simulation.status == SimulationStatus.PAUSED

    assert result.has_audio is False

    assert components.session.is_paused is True

    components.tts.generate_speech.assert_not_awaited()


@pytest.mark.asyncio
async def test_manual_stop(components):

    result = await components.pipeline.process_text(
        session_id=components.session.session_id,
        student_message="Stop",
    )

    assert result.is_system_response is True

    assert result.simulation.status == (SimulationStatus.TERMINATED)

    assert result.speech is None

    assert result.has_audio is False

    assert components.session.is_active is False

    components.tts.generate_speech.assert_not_awaited()


@pytest.mark.asyncio
async def test_paused_session_blocks_audio(components):

    components.sessions.pause_session(components.session.session_id)

    with pytest.raises(SessionError):
        await components.pipeline.process_audio(
            session_id=components.session.session_id,
            audio_bytes=create_wav(),
            filename="student.wav",
        )

    components.stt.transcribe.assert_not_awaited()

    components.tts.generate_speech.assert_not_awaited()


@pytest.mark.asyncio
async def test_terminated_session_blocks_audio(components):

    session_id = components.session.session_id

    components.sessions.end_session(session_id)

    with pytest.raises(SessionError):
        await components.pipeline.process_audio(
            session_id=session_id,
            audio_bytes=create_wav(),
            filename="student.wav",
        )

    components.stt.transcribe.assert_not_awaited()

    components.tts.generate_speech.assert_not_awaited()


# ============================================================
# Concurrent Session Interruption
# ============================================================


@pytest.mark.asyncio
async def test_pause_during_transcription(components):

    async def interrupted_transcription(**kwargs):

        components.sessions.pause_session(components.session.session_id)

        return create_transcription()

    components.stt.transcribe.side_effect = interrupted_transcription

    with pytest.raises(SessionError):
        await components.pipeline.process_audio(
            session_id=components.session.session_id,
            audio_bytes=create_wav(),
            filename="student.wav",
        )

    components.conversation.process_message.assert_not_awaited()

    components.tts.generate_speech.assert_not_awaited()


@pytest.mark.asyncio
async def test_pause_during_speech_generation(components):

    async def interrupted_generation(**kwargs):

        components.sessions.pause_session(components.session.session_id)

        return create_speech_result()

    components.tts.generate_speech.side_effect = interrupted_generation

    with pytest.raises(SessionError):
        await components.pipeline.process_text(
            session_id=components.session.session_id,
            student_message="Good morning Margaret.",
        )


@pytest.mark.asyncio
async def test_termination_during_speech_generation(components):

    async def interrupted_generation(**kwargs):

        components.sessions.end_session(components.session.session_id)

        return create_speech_result()

    components.tts.generate_speech.side_effect = interrupted_generation

    with pytest.raises(SessionError):
        await components.pipeline.process_text(
            session_id=components.session.session_id,
            student_message="Good morning Margaret.",
        )


@pytest.mark.asyncio
async def test_pending_check_in_blocks_stale_audio(components):

    async def interrupted_generation(**kwargs):

        components.session.pending_check_in = True

        return create_speech_result()

    components.tts.generate_speech.side_effect = interrupted_generation

    with pytest.raises(SessionError):
        await components.pipeline.process_text(
            session_id=components.session.session_id,
            student_message="Good morning Margaret.",
        )


@pytest.mark.asyncio
async def test_newer_turn_blocks_stale_audio(components):

    async def newer_turn(**kwargs):

        components.session.memory_manager.memory.current_turn += 1

        return create_speech_result()

    components.tts.generate_speech.side_effect = newer_turn

    with pytest.raises(SessionError):
        await components.pipeline.process_text(
            session_id=components.session.session_id,
            student_message="Good morning Margaret.",
        )


# ============================================================
# Cancellation
# ============================================================


@pytest.mark.asyncio
async def test_transcription_cancellation(components):

    components.stt.transcribe.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await components.pipeline.process_audio(
            session_id=components.session.session_id,
            audio_bytes=create_wav(),
            filename="student.wav",
        )

    components.conversation.process_message.assert_not_awaited()

    components.tts.generate_speech.assert_not_awaited()


@pytest.mark.asyncio
async def test_speech_generation_cancellation(components):

    components.tts.generate_speech.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await components.pipeline.process_text(
            session_id=components.session.session_id,
            student_message="Good morning Margaret.",
        )


# ============================================================
# Session Isolation
# ============================================================


@pytest.mark.asyncio
async def test_session_isolation(components):

    second_session = components.sessions.create_session()

    await components.pipeline.process_text(
        session_id=components.session.session_id,
        student_message="I'm having a panic attack.",
    )

    assert components.session.is_paused is True

    assert second_session.is_paused is False

    result = await components.pipeline.process_text(
        session_id=second_session.session_id,
        student_message="Good morning Margaret.",
    )

    assert result.session_id == second_session.session_id

    assert result.has_audio is True
