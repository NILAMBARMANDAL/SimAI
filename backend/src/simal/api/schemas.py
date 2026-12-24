from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class APIModel(BaseModel):
    """Base API validation model."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


class SessionResponse(APIModel):
    """New simulation session."""

    session_id: UUID
    status: Literal["active"]
    character: str
    created_at: datetime
    timeout_minutes: int


class TextMessageRequest(APIModel):
    """Student text message."""

    message: str = Field(
        min_length=1,
        max_length=2000,
    )


class ConversationResponse(APIModel):
    """Public conversation response."""

    session_id: UUID

    response_text: str

    response_source: str

    status: str

    requires_trainer: bool

    requires_confirmation: bool

    transcription: str | None = None

    audio_base64: str | None = None

    audio_format: str | None = None

    has_audio: bool = False

    fallback_reason: str | None = None

    latency_seconds: float = Field(ge=0)

    feedback: dict | None = None


class SessionControlResponse(APIModel):
    """Response returned by manual session controls."""

    session_id: UUID

    status: Literal["paused", "terminated"]

    message: str

    feedback: dict | None = None
