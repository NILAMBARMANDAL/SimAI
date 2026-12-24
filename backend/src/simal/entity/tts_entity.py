from enum import StrEnum
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from simal.entity.conversation_entity import (
    Emotion,
    VoiceStyle,
)


class SpeechGenerationStatus(StrEnum):
    """Describe the outcome of speech generation."""

    SUCCESS = "success"
    TEXT_ONLY = "text_only"


class SpeechFallbackReason(StrEnum):
    """Describe why audio generation was unavailable."""

    TIMEOUT = "timeout"
    API_ERROR = "api_error"
    EMPTY_AUDIO = "empty_audio"
    INVALID_AUDIO = "invalid_audio"
    NETWORK_ERROR = "network_error"
    GENERATION_FAILED = "generation_failed"

    RATE_LIMITED = "rate_limited"

    COOLDOWN_ACTIVE = "cooldown_active"

    DEVELOPMENT_MODE = "development_mode"

    DISABLED = "disabled"


class SpeechGenerationResult(BaseModel):
    """Validated speech generation result for Margaret."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    text: str = Field(
        min_length=1,
        max_length=500,
    )

    provider: Literal["google"] = "google"

    model: str = Field(
        min_length=1,
    )

    voice_id: Literal["Gacrux"] = "Gacrux"

    voice_gender: Literal["female"] = "female"

    emotion: Emotion

    voice_style: VoiceStyle

    status: SpeechGenerationStatus

    audio_bytes: bytes | None = Field(
        default=None,
        exclude=True,
        repr=False,
        strict=True,
    )

    audio_format: Literal["wav"] | None = None

    duration_seconds: float | None = Field(
        default=None,
        gt=0,
    )

    latency_seconds: float = Field(
        ge=0,
    )

    attempts: int = Field(
        default=1,
        ge=0,
    )

    fallback_reason: SpeechFallbackReason | None = None

    @property
    def has_audio(self) -> bool:
        """Return whether audio is available for playback."""

        return self.status == SpeechGenerationStatus.SUCCESS and bool(self.audio_bytes)

    @property
    def is_fallback(self) -> bool:
        """Return whether text-only fallback was used."""

        return self.status == SpeechGenerationStatus.TEXT_ONLY

    @property
    def audio_size_bytes(self) -> int:
        """Return the generated audio size in bytes."""

        if self.audio_bytes is None:
            return 0

        return len(self.audio_bytes)

    @property
    def audio_size_kb(self) -> float:
        """Return the generated audio size in kilobytes."""

        return round(
            self.audio_size_bytes / 1024,
            3,
        )

    @property
    def real_time_factor(self) -> float | None:
        """Return generation time divided by audio duration."""

        if self.duration_seconds is None:
            return None

        return round(
            self.latency_seconds / self.duration_seconds,
            4,
        )

    @model_validator(mode="after")
    def validate_generation_result(self):
        """Prevent inconsistent speech generation results."""

        skipped_request = self.fallback_reason in {
            SpeechFallbackReason.DEVELOPMENT_MODE,
            SpeechFallbackReason.DISABLED,
            SpeechFallbackReason.COOLDOWN_ACTIVE,
        }

        if skipped_request and self.attempts != 0:
            raise ValueError("Skipped requests require zero attempts")

        if not skipped_request and self.attempts < 1:
            raise ValueError("Provider requests require at least one attempt")

        if self.status == SpeechGenerationStatus.SUCCESS:
            if not self.audio_bytes:
                raise ValueError("Successful speech generation requires audio")

            if self.audio_format is None:
                raise ValueError(
                    "Successful speech generation requires an audio format"
                )

            if self.duration_seconds is None:
                raise ValueError("Successful speech generation requires audio duration")

            if self.fallback_reason is not None:
                raise ValueError("Successful speech cannot contain a fallback reason")

            if (
                len(self.audio_bytes) < 12
                or self.audio_bytes[:4] != b"RIFF"
                or self.audio_bytes[8:12] != b"WAVE"
            ):
                raise ValueError("Generated audio must contain a WAV header")

        elif self.status == SpeechGenerationStatus.TEXT_ONLY:
            if self.audio_bytes is not None:
                raise ValueError("Text-only fallback cannot contain audio")

            if self.audio_format is not None:
                raise ValueError("Text-only fallback cannot contain an audio format")

            if self.duration_seconds is not None:
                raise ValueError("Text-only fallback cannot contain audio duration")

            if self.fallback_reason is None:
                raise ValueError("Text-only fallback requires a reason")

        return self
