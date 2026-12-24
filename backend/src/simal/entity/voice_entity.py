from enum import StrEnum
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from simal.entity.simulation_entity import (
    ResponseSource,
    SimulationResult,
)
from simal.entity.speech_entity import TranscriptionResult
from simal.entity.tts_entity import SpeechGenerationResult


class VoiceInputType(StrEnum):
    """Identify how a student submitted a message."""

    AUDIO = "audio"
    TEXT = "text"


class VoiceConversationResult(BaseModel):
    """Combined result of a voice simulation turn."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    input_type: VoiceInputType

    simulation: SimulationResult

    transcription: TranscriptionResult | None = None

    speech: SpeechGenerationResult | None = None

    total_latency_seconds: float = Field(
        ge=0,
    )

    @property
    def session_id(self) -> UUID:
        """Return the simulation session identifier."""

        return self.simulation.session_id

    @property
    def response_text(self) -> str:
        """Return Margaret's dialogue or a system message."""

        return self.simulation.response_text

    @property
    def response_source(self) -> ResponseSource:
        """Identify the response source."""

        return self.simulation.response_source

    @property
    def has_audio(self) -> bool:
        """Determine whether playable audio is available."""

        return self.speech is not None and self.speech.has_audio

    @property
    def audio_bytes(self) -> bytes | None:
        """Return generated audio when available."""

        if self.speech is None:
            return None

        return self.speech.audio_bytes

    @property
    def is_fallback(self) -> bool:
        """Determine whether speech generation fell back to text."""

        return self.speech is not None and self.speech.is_fallback

    @property
    def is_system_response(self) -> bool:
        """Identify system interventions."""

        return self.response_source == ResponseSource.SYSTEM

    @property
    def requires_trainer(self) -> bool:
        """Determine whether trainer guidance is required."""

        return self.simulation.requires_trainer

    @property
    def stt_latency_seconds(self) -> float:
        """Return speech recognition latency."""

        if self.transcription is None:
            return 0.0

        return self.transcription.latency_seconds

    @property
    def simulation_latency_seconds(self) -> float:
        """Return simulation processing latency."""

        return self.simulation.latency_seconds

    @property
    def tts_latency_seconds(self) -> float:
        """Return speech generation latency."""

        if self.speech is None:
            return 0.0

        return self.speech.latency_seconds

    @model_validator(mode="after")
    def validate_voice_result(self):
        """Prevent inconsistent voice conversation results."""

        if self.input_type == VoiceInputType.TEXT:
            if self.transcription is not None:
                raise ValueError("Text input cannot contain a transcription")

        if self.input_type == VoiceInputType.AUDIO:
            if self.simulation.is_margaret_response and self.transcription is None:
                raise ValueError("Audio conversation requires a transcription")

        if self.is_system_response:
            if self.speech is not None:
                raise ValueError("System responses cannot use Margaret's voice")

            if self.transcription is not None:
                raise ValueError(
                    "System interventions must exclude student transcripts"
                )

            return self

        if self.speech is None:
            raise ValueError("Margaret responses require a speech generation result")

        if self.speech.text != self.simulation.response_text.strip():
            raise ValueError("Speech text must match Margaret's response")

        if self.speech.voice_id != "Gacrux":
            raise ValueError("Unexpected Margaret voice identity")

        persona_result = self.simulation.persona_result

        if persona_result is None:
            raise ValueError("Margaret responses require a persona result")

        if self.speech.emotion != persona_result.response.emotion:
            raise ValueError("Speech emotion must match Margaret's emotion")

        if self.speech.voice_style != persona_result.response.voice_style:
            raise ValueError("Speech style must match Margaret's voice style")

        return self
