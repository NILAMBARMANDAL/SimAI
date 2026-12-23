from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class TranscriptionResult(BaseModel):
    """Validated speech-to-text transcription result."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    text: str = Field(
        min_length=1,
        max_length=2000,
    )

    provider: str = Field(
        min_length=1,
    )

    model: str = Field(
        min_length=1,
    )

    language: str | None = Field(
        default=None,
        min_length=1,
    )

    duration_seconds: float | None = Field(
        default=None,
        gt=0,
    )

    latency_seconds: float = Field(
        ge=0,
    )

    attempts: int = Field(
        default=1,
        ge=1,
    )

    @property
    def word_count(self) -> int:
        """Return the number of recognised words."""

        return len(self.text.split())

    @property
    def real_time_factor(self) -> float | None:
        """Return processing time divided by audio duration."""

        if self.duration_seconds is None:
            return None

        return round(
            self.latency_seconds / self.duration_seconds,
            4,
        )
