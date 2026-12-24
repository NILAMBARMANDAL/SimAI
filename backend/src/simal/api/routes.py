import base64
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    UploadFile,
)

from simal.api.dependencies import (
    ApplicationServices,
    get_services,
)
from simal.api.schemas import (
    ConversationResponse,
    SessionControlResponse,
    SessionResponse,
    TextMessageRequest,
)
from simal.exception import (
    AudioValidationError,
    FeedbackError,
    SafetyError,
    SessionError,
    SpeechToTextError,
)

router = APIRouter(
    prefix="/api/v1",
    tags=["Simulation"],
)

Services = Annotated[
    ApplicationServices,
    Depends(get_services),
]


def build_conversation_response(result) -> ConversationResponse:
    """Expose only student-facing simulation information."""

    simulation = result.simulation

    speech = result.speech

    audio_base64 = None
    audio_format = None
    fallback_reason = None
    transcription = None
    feedback = None

    if speech is not None:
        if speech.has_audio and speech.audio_bytes:
            audio_base64 = base64.b64encode(speech.audio_bytes).decode("ascii")

            audio_format = speech.audio_format

        if speech.fallback_reason is not None:
            fallback_reason = speech.fallback_reason.value

    if result.transcription is not None and simulation.is_margaret_response:
        transcription = result.transcription.text

    if simulation.feedback is not None:
        feedback = simulation.feedback.model_dump(
            mode="json",
            exclude={"token_usage"},
        )

    return ConversationResponse(
        session_id=simulation.session_id,
        response_text=simulation.response_text,
        response_source=simulation.response_source.value,
        status=simulation.status.value,
        requires_trainer=simulation.requires_trainer,
        requires_confirmation=simulation.requires_confirmation,
        transcription=transcription,
        audio_base64=audio_base64,
        audio_format=audio_format,
        has_audio=audio_base64 is not None,
        fallback_reason=fallback_reason,
        latency_seconds=result.total_latency_seconds,
        feedback=feedback,
    )


@router.post(
    "/sessions",
    response_model=SessionResponse,
    status_code=201,
)
async def create_session(
    services: Services,
) -> SessionResponse:
    """Start a new fictional simulation."""

    try:
        session = services.sessions.create_session()

    except SessionError as error:
        raise HTTPException(
            status_code=503,
            detail="Unable to create a new session",
        ) from error

    return SessionResponse(
        session_id=session.session_id,
        status="active",
        character=services.manager.params.character.name,
        created_at=session.created_at,
        timeout_minutes=(services.manager.config.session.timeout_minutes),
    )


@router.post(
    "/sessions/{session_id}/text",
    response_model=ConversationResponse,
)
async def process_text(
    session_id: UUID,
    request: TextMessageRequest,
    services: Services,
) -> ConversationResponse:
    """Process a student text message."""

    try:
        result = await services.voice.process_text(
            session_id=session_id,
            student_message=request.message,
        )

        return build_conversation_response(result)

    except SessionError as error:
        raise HTTPException(
            status_code=409,
            detail="Session is unavailable or paused",
        ) from error

    except SafetyError as error:
        raise HTTPException(
            status_code=422,
            detail="Unable to process this message safely",
        ) from error


@router.post(
    "/sessions/{session_id}/audio",
    response_model=ConversationResponse,
)
async def process_audio(
    session_id: UUID,
    audio: UploadFile,
    services: Services,
) -> ConversationResponse:
    """Process a student voice recording."""

    try:
        max_bytes = services.manager.config.audio.max_file_size_mb * 1024 * 1024

        audio_bytes = await audio.read(max_bytes + 1)

        if len(audio_bytes) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail="Audio file exceeds maximum size",
            )

        result = await services.voice.process_audio(
            session_id=session_id,
            audio_bytes=audio_bytes,
            filename=audio.filename or "recording.webm",
        )

        return build_conversation_response(result)

    except AudioValidationError as error:
        raise HTTPException(
            status_code=422,
            detail="Invalid or unsupported audio recording",
        ) from error

    except SpeechToTextError as error:
        status = error.provider_status
        if status in (401, 403):
            raise HTTPException(
                503, "Speech provider denied access. Please type your message."
            ) from error
        if status == 429:
            raise HTTPException(
                429, "Speech recognition is rate limited. Wait or type your message."
            ) from error
        if error.reason == "empty":
            raise HTTPException(
                422, "No speech detected. Try recording again."
            ) from error
        if status in (400, 413, 415, 422):
            raise HTTPException(
                422,
                "Speech provider could not process this recording. Try a shorter clip or type.",
            ) from error
        if error.reason in ("connection", "timeout") or status in (408, 504):
            raise HTTPException(
                504, "Speech service did not respond. Try again or type your message."
            ) from error
        raise HTTPException(
            502, "Speech recognition is unavailable. Please type your message."
        ) from error

    except SessionError as error:
        raise HTTPException(
            status_code=409,
            detail="Session is unavailable or paused",
        ) from error

    except SafetyError as error:
        raise HTTPException(
            status_code=422,
            detail="Unable to process this message safely",
        ) from error

    finally:
        await audio.close()


# ============================================================
# Pause Simulation
# ============================================================


@router.post(
    "/sessions/{session_id}/pause",
    response_model=SessionControlResponse,
)
async def pause_session(
    session_id: UUID,
    services: Services,
) -> SessionControlResponse:
    """Pause the current simulation."""

    try:
        services.simulation.pause_session(
            session_id=session_id,
        )

    except SessionError as error:
        raise HTTPException(
            status_code=409,
            detail="Session is unavailable or already paused",
        ) from error

    return SessionControlResponse(
        session_id=session_id,
        status="paused",
        message=(
            "The simulation has been paused. "
            "You can speak with your trainer before continuing."
        ),
    )


# ============================================================
# Complete Simulation
# ============================================================


@router.post(
    "/sessions/{session_id}/end",
    response_model=SessionControlResponse,
)
async def end_session(
    session_id: UUID,
    services: Services,
) -> SessionControlResponse:
    """Complete the simulation and return educational feedback."""

    try:
        feedback = await services.simulation.complete_session(
            session_id=session_id,
        )

    except SessionError as error:
        raise HTTPException(
            status_code=409,
            detail="Session is unavailable or has already ended",
        ) from error

    except FeedbackError as error:
        raise HTTPException(
            status_code=503,
            detail="Educational feedback is unavailable",
        ) from error

    if feedback.session_id != session_id:
        raise HTTPException(
            status_code=500,
            detail="Feedback session mismatch",
        )

    return SessionControlResponse(
        session_id=session_id,
        status="terminated",
        message="The simulation has ended.",
        feedback=feedback.model_dump(
            mode="json",
            exclude={"token_usage"},
        ),
    )
