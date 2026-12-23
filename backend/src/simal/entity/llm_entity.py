from pydantic import BaseModel, ConfigDict, Field


class TokenUsage(BaseModel):
    """Token consumption for a single LLM request."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int | None = Field(default=None, ge=0)

    output_tokens: int | None = Field(default=None, ge=0)

    total_tokens: int | None = Field(default=None, ge=0)


class LLMResponse(BaseModel):
    """Standardized response returned by the LLM service."""

    model_config = ConfigDict(
        frozen=True,
        str_strip_whitespace=True,
    )

    text: str = Field(min_length=1)

    model: str

    latency_seconds: float = Field(ge=0)

    token_usage: TokenUsage

    attempts: int = Field(ge=1)
