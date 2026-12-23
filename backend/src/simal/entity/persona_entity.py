from pydantic import BaseModel, ConfigDict, Field

from simal.entity.conversation_entity import MargaretResponse
from simal.entity.llm_entity import TokenUsage


class PersonaResult(BaseModel):
    """Validated persona response and generation metadata."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    response: MargaretResponse

    model: str

    latency_seconds: float = Field(ge=0)

    token_usage: TokenUsage

    attempts: int = Field(ge=1)
