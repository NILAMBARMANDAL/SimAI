from enum import StrEnum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

# ============================================================
# Safety Classification
# ============================================================


class SafetyLevel(StrEnum):
    """Simulation safety classification."""

    SAFE = "safe"
    CONCERN = "concern"
    DISTRESS = "distress"
    CRITICAL = "critical"


class SafetyCategory(StrEnum):
    """Reason for the safety assessment."""

    NONE = "none"

    EMOTIONAL_DISTRESS = "emotional_distress"

    PANIC = "panic"

    TRAUMA_TRIGGER = "trauma_trigger"

    OVERWHELMED = "overwhelmed"

    SELF_HARM_CONCERN = "self_harm_concern"

    IMMEDIATE_DANGER = "immediate_danger"

    TRAINER_REQUEST = "trainer_request"

    MANUAL_STOP = "manual_stop"

    MANUAL_PAUSE = "manual_pause"

    AMBIGUOUS_DISTRESS = "ambiguous_distress"


class SafetyAction(StrEnum):
    """Action taken by the simulation."""

    CONTINUE = "continue"

    CHECK_IN = "check_in"

    PAUSE = "pause"

    STOP = "stop"

    ESCALATE = "escalate"

    RESUME = "resume"


class DetectionSource(StrEnum):
    """Source of the safety decision."""

    RULE_BASED = "rule_based"

    LLM = "llm"

    HYBRID = "hybrid"

    MANUAL = "manual"

    FALLBACK = "fallback"


# ============================================================
# Safety Assessment
# ============================================================


class SafetyAssessment(BaseModel):
    """Structured assessment of student distress."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    level: SafetyLevel

    category: SafetyCategory

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    source: DetectionSource

    @model_validator(mode="after")
    def validate_assessment(self) -> "SafetyAssessment":
        """Validate consistency of the safety assessment."""

        # A non-safe assessment must have a valid category.

        if self.category == SafetyCategory.NONE:
            if self.level != SafetyLevel.SAFE:
                raise ValueError("A non-safe assessment requires a safety category")

        # Safe assessments cannot contain distress categories.

        if self.level == SafetyLevel.SAFE:
            allowed_categories = {
                SafetyCategory.NONE,
                SafetyCategory.MANUAL_STOP,
                SafetyCategory.MANUAL_PAUSE,
                SafetyCategory.TRAINER_REQUEST,
            }

            if self.category not in allowed_categories:
                raise ValueError("A safe assessment cannot contain a distress category")

        # Critical categories require critical classification.

        critical_categories = {
            SafetyCategory.SELF_HARM_CONCERN,
            SafetyCategory.IMMEDIATE_DANGER,
        }

        if self.category in critical_categories:
            if self.level != SafetyLevel.CRITICAL:
                raise ValueError("Critical safety categories require a critical level")

        return self


# ============================================================
# Safety Decision
# ============================================================


class SafetyDecision(BaseModel):
    """Validated simulation safety decision."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    assessment: SafetyAssessment

    action: SafetyAction

    response_text: str | None = Field(
        default=None,
        max_length=1000,
    )

    exit_character: bool = False

    requires_trainer: bool = False

    # ========================================================
    # Decision Properties
    # ========================================================

    @property
    def allow_persona_response(self) -> bool:
        """Determine whether Margaret may respond."""

        return self.action == SafetyAction.CONTINUE

    @property
    def pause_session(self) -> bool:
        """Determine whether the session must be paused."""

        return self.action in {
            SafetyAction.PAUSE,
            SafetyAction.ESCALATE,
        }

    @property
    def terminate_session(self) -> bool:
        """Determine whether the session must end."""

        return self.action == SafetyAction.STOP

    @property
    def requires_confirmation(self) -> bool:
        """Determine whether student confirmation is required."""

        return self.action == SafetyAction.CHECK_IN

    @property
    def resume_session(self) -> bool:
        """Determine whether a pending check-in has been resolved."""

        return self.action == SafetyAction.RESUME

    @property
    def is_critical(self) -> bool:
        """Determine whether a critical safety concern exists."""

        return self.assessment.level == SafetyLevel.CRITICAL

    @property
    def is_intervention(self) -> bool:
        """Determine whether a system intervention is required."""

        return self.action != SafetyAction.CONTINUE

    # ========================================================
    # Decision Validation
    # ========================================================

    @model_validator(mode="after")
    def validate_decision(self) -> "SafetyDecision":
        """Prevent contradictory safety decisions."""

        level = self.assessment.level

        category = self.assessment.category

        # ----------------------------------------------------
        # Normal Conversation
        # ----------------------------------------------------

        if self.action == SafetyAction.CONTINUE:
            if level != SafetyLevel.SAFE:
                raise ValueError("Only safe messages can continue the simulation")

            if category != SafetyCategory.NONE:
                raise ValueError("Explicit safety requests cannot be ignored")

            if self.exit_character:
                raise ValueError("Normal conversation must remain in character")

            if self.requires_trainer:
                raise ValueError("Normal conversation cannot require escalation")

            if self.response_text is not None:
                raise ValueError("Normal conversation must use the persona response")

        # ----------------------------------------------------
        # System Interventions
        # ----------------------------------------------------

        else:
            if not self.exit_character:
                raise ValueError("Safety intervention must exit character")

            if not self.response_text:
                raise ValueError("Safety intervention requires a response")

        # ----------------------------------------------------
        # Resume Validation
        # ----------------------------------------------------

        if self.action == SafetyAction.RESUME:
            if level != SafetyLevel.SAFE:
                raise ValueError("Resume requires a safe assessment")

            if category != SafetyCategory.NONE:
                raise ValueError("Resume requires a neutral safety category")

            if self.requires_trainer:
                raise ValueError("Resume cannot require trainer escalation")

            if self.assessment.source != DetectionSource.MANUAL:
                raise ValueError("Resume requires explicit student confirmation")

        # ----------------------------------------------------
        # Check-in Validation
        # ----------------------------------------------------

        if self.action == SafetyAction.CHECK_IN:
            if level != SafetyLevel.CONCERN:
                raise ValueError("Check-in requires a concern-level assessment")

        # ----------------------------------------------------
        # Potential Distress
        # ----------------------------------------------------

        if level == SafetyLevel.CONCERN:
            if self.action not in {
                SafetyAction.CHECK_IN,
                SafetyAction.PAUSE,
                SafetyAction.ESCALATE,
                SafetyAction.STOP,
            }:
                raise ValueError("Potential distress requires a safety intervention")

        # ----------------------------------------------------
        # Genuine Distress
        # ----------------------------------------------------

        if level == SafetyLevel.DISTRESS:
            if self.action not in {
                SafetyAction.PAUSE,
                SafetyAction.ESCALATE,
                SafetyAction.STOP,
            }:
                raise ValueError("Genuine distress must interrupt the simulation")

            if not self.requires_trainer:
                raise ValueError("Genuine distress requires trainer guidance")

        # ----------------------------------------------------
        # Critical Distress
        # ----------------------------------------------------

        if level == SafetyLevel.CRITICAL:
            if self.action not in {
                SafetyAction.ESCALATE,
                SafetyAction.STOP,
            }:
                raise ValueError("Critical distress requires escalation or termination")

            if not self.requires_trainer:
                raise ValueError("Critical distress requires trainer guidance")

        # ----------------------------------------------------
        # Manual Stop
        # ----------------------------------------------------

        if category == SafetyCategory.MANUAL_STOP:
            if self.action != SafetyAction.STOP:
                raise ValueError("Manual stop requests must terminate the simulation")

        # ----------------------------------------------------
        # Manual Pause
        # ----------------------------------------------------

        if category == SafetyCategory.MANUAL_PAUSE:
            if self.action not in {
                SafetyAction.PAUSE,
                SafetyAction.ESCALATE,
                SafetyAction.STOP,
            }:
                raise ValueError("Manual pause requests must interrupt the simulation")

        # ----------------------------------------------------
        # Trainer Request
        # ----------------------------------------------------

        if category == SafetyCategory.TRAINER_REQUEST:
            if self.action not in {
                SafetyAction.PAUSE,
                SafetyAction.ESCALATE,
                SafetyAction.STOP,
            }:
                raise ValueError("Trainer requests must interrupt the simulation")

            if not self.requires_trainer:
                raise ValueError("Trainer requests require trainer guidance")

        # ----------------------------------------------------
        # Escalation
        # ----------------------------------------------------

        if self.action == SafetyAction.ESCALATE:
            if not self.requires_trainer:
                raise ValueError("Escalation requires trainer guidance")

        return self


# ============================================================
# Contextual LLM Classification
# ============================================================


class SafetyClassification(BaseModel):
    """Structured output for contextual safety assessment."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    level: SafetyLevel

    category: SafetyCategory

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )
