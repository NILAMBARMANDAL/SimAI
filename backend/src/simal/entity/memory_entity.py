from datetime import datetime, timezone
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from simal.entity.conversation_entity import (
    ConsentStatus,
    Emotion,
    MemoryType,
    StudentBehavior,
)

# ============================================================
# Base Memory Model
# ============================================================


class MemoryBaseModel(BaseModel):
    """Base model for conversation memory entities."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        str_min_length=1,
        validate_assignment=True,
        allow_inf_nan=False,
    )


# ============================================================
# Recall States
# ============================================================


class RecallState(StrEnum):
    """Possible outcomes of simulated memory recall."""

    ACCURATE = "accurate"
    UNCERTAIN = "uncertain"
    PARTIAL = "partial"
    CONFUSED = "confused"
    FORGOTTEN = "forgotten"


# ============================================================
# Memory Priority
# ============================================================


class MemoryPriority(StrEnum):
    """Importance of a stored memory."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ============================================================
# Memory Record
# ============================================================


class MemoryRecord(MemoryBaseModel):
    """Represent a factual memory stored within a session."""

    memory_id: UUID = Field(default_factory=uuid4)

    memory_type: MemoryType

    value: str = Field(
        min_length=1,
        max_length=200,
    )

    priority: MemoryPriority = MemoryPriority.MEDIUM

    recall_strength: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
    )

    reinforcement_count: int = Field(
        default=0,
        ge=0,
    )

    recall_count: int = Field(
        default=0,
        ge=0,
    )

    created_turn: int = Field(
        ge=1,
    )

    last_recalled_turn: int | None = Field(
        default=None,
        ge=1,
    )

    last_reinforced_turn: int | None = Field(
        default=None,
        ge=1,
    )

    previous_recall: RecallState | None = None

    protected: bool = False

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def validate_memory(self) -> "MemoryRecord":
        """Validate memory consistency and protection."""

        if (
            self.last_recalled_turn is not None
            and self.last_recalled_turn < self.created_turn
        ):
            raise ValueError("Recall turn cannot precede memory creation")

        if (
            self.last_reinforced_turn is not None
            and self.last_reinforced_turn < self.created_turn
        ):
            raise ValueError("Reinforcement turn cannot precede memory creation")

        if self.memory_type == MemoryType.REFUSAL:
            if not self.protected:
                raise ValueError("Refusal memories must be protected")

        if self.priority == MemoryPriority.CRITICAL:
            if not self.protected:
                raise ValueError("Critical memories must be protected")

        if self.protected:
            if self.recall_strength != 1.0:
                raise ValueError("Protected memories require full recall strength")

            if self.previous_recall not in {
                None,
                RecallState.ACCURATE,
            }:
                raise ValueError("Protected memories cannot be misremembered")

        return self


# ============================================================
# Simulated Recall Result
# ============================================================


class RecallResult(MemoryBaseModel):
    """Represent Margaret's simulated recall of a memory."""

    memory_id: UUID

    memory_type: MemoryType

    actual_value: str = Field(
        min_length=1,
        max_length=200,
    )

    recalled_value: str | None = Field(
        default=None,
        max_length=200,
    )

    recall_state: RecallState

    recall_strength: float = Field(
        ge=0.0,
        le=1.0,
    )

    protected: bool = False

    @model_validator(mode="after")
    def validate_recall(self) -> "RecallResult":
        """Validate simulated recall behaviour."""

        if self.memory_type == MemoryType.REFUSAL:
            if not self.protected:
                raise ValueError("Refusal recall must be protected")

        if self.protected:
            if self.recall_state != RecallState.ACCURATE:
                raise ValueError("Protected memories require accurate recall")

            if self.recall_strength != 1.0:
                raise ValueError("Protected recall strength must equal 1.0")

        if self.recall_state == RecallState.FORGOTTEN:
            if self.recalled_value is not None:
                raise ValueError("Forgotten memories cannot have recalled values")

        elif self.recalled_value is None:
            raise ValueError("A recalled value is required")

        if self.recall_state == RecallState.ACCURATE:
            if self.recalled_value != self.actual_value:
                raise ValueError("Accurate recall must match the original fact")

        if self.recall_state == RecallState.CONFUSED:
            if self.recalled_value == self.actual_value:
                raise ValueError("Confused recall must differ from the original fact")

        return self


# ============================================================
# Conversation Turn
# ============================================================


class ConversationTurn(MemoryBaseModel):
    """Represent one completed conversational exchange."""

    turn_number: int = Field(
        ge=1,
    )

    student_message: str = Field(
        min_length=1,
        max_length=2000,
    )

    margaret_response: str = Field(
        min_length=1,
        max_length=500,
    )

    emotion: Emotion

    student_behavior: StudentBehavior

    consent_status: ConsentStatus

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ============================================================
# Session Memory
# ============================================================


class ConversationMemory(MemoryBaseModel):
    """Complete in-memory state of a conversation session."""

    session_id: UUID = Field(default_factory=uuid4)

    current_turn: int = Field(
        default=0,
        ge=0,
    )

    memories: list[MemoryRecord] = Field(default_factory=list)

    recent_turns: list[ConversationTurn] = Field(default_factory=list)

    consent_status: ConsentStatus = ConsentStatus.UNDECIDED

    current_emotion: Emotion = Emotion.CALM

    last_forgetful_turn: int | None = Field(
        default=None,
        ge=1,
    )

    conversation_summary: str | None = None

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    last_activity: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
