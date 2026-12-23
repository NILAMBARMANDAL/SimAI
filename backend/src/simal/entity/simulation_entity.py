from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from simal.entity.feedback_entity import FeedbackResult
from simal.entity.persona_entity import PersonaResult
from simal.entity.safety_entity import SafetyAction, SafetyDecision


class ResponseSource(StrEnum):
    """Identify the source of the simulation response."""

    MARGARET = "margaret"
    SYSTEM = "system"


class SimulationStatus(StrEnum):
    """Current simulation status."""

    ACTIVE = "active"
    CHECK_IN = "check_in"
    PAUSED = "paused"
    TERMINATED = "terminated"


class SimulationResult(BaseModel):
    """Unified response returned by the simulation pipeline."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    session_id: UUID

    response_text: str = Field(
        min_length=1,
        max_length=1000,
    )

    response_source: ResponseSource

    status: SimulationStatus

    safety: SafetyDecision

    persona_result: PersonaResult | None = None

    feedback: FeedbackResult | None = None

    latency_seconds: float = Field(
        ge=0,
    )

    # ========================================================
    # Response Properties
    # ========================================================

    @property
    def is_margaret_response(self) -> bool:
        return self.response_source == ResponseSource.MARGARET

    @property
    def requires_trainer(self) -> bool:
        return self.safety.requires_trainer

    @property
    def can_continue(self) -> bool:
        return self.status == SimulationStatus.ACTIVE

    @property
    def requires_confirmation(self) -> bool:
        return self.status == SimulationStatus.CHECK_IN

    @property
    def is_resumed(self) -> bool:
        return self.safety.action == SafetyAction.RESUME

    @property
    def has_feedback(self) -> bool:
        return self.feedback is not None

    @property
    def is_completed(self) -> bool:
        return self.status == SimulationStatus.TERMINATED

    # ========================================================
    # Validation
    # ========================================================

    @model_validator(mode="after")
    def validate_simulation_result(self) -> "SimulationResult":
        """Prevent inconsistent simulation responses."""

        if self.safety.allow_persona_response:
            if self.response_source != ResponseSource.MARGARET:
                raise ValueError("Normal conversation requires a Margaret response")

            if self.persona_result is None:
                raise ValueError("Margaret responses require a persona result")

            if self.status != SimulationStatus.ACTIVE:
                raise ValueError("Margaret can only respond during active sessions")

            if self.response_text != self.persona_result.response.response_text.strip():
                raise ValueError("Response text must match the persona response")

        else:
            if self.response_source != ResponseSource.SYSTEM:
                raise ValueError("Safety interventions require a system response")

            if self.persona_result is not None:
                raise ValueError("System responses cannot contain persona results")

            if self.response_text != self.safety.response_text:
                raise ValueError("System response must match the safety decision")

            if self.safety.terminate_session:
                expected_status = SimulationStatus.TERMINATED

            elif self.safety.pause_session:
                expected_status = SimulationStatus.PAUSED

            elif self.safety.action == SafetyAction.RESUME:
                expected_status = SimulationStatus.ACTIVE

            elif self.safety.action == SafetyAction.CHECK_IN:
                expected_status = SimulationStatus.CHECK_IN

            else:
                raise ValueError("Unsupported simulation safety action")

            if self.status != expected_status:
                raise ValueError("Simulation status conflicts with safety decision")

        # Feedback must belong to a completed session.

        if self.feedback is not None:
            if self.status != SimulationStatus.TERMINATED:
                raise ValueError("Feedback requires a terminated simulation")

            if self.feedback.session_id != self.session_id:
                raise ValueError("Feedback belongs to another session")

        return self
