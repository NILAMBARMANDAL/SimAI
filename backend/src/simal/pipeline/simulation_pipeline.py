import re
import time
from uuid import UUID

from simal.components.safety_engine import SafetyEngine
from simal.components.session_manager import (
    SessionContext,
    SessionManager,
)
from simal.config.configuration import ConfigurationManager
from simal.entity.safety_entity import (
    DetectionSource,
    SafetyAction,
    SafetyAssessment,
    SafetyCategory,
    SafetyDecision,
    SafetyLevel,
)
from simal.entity.simulation_entity import (
    ResponseSource,
    SimulationResult,
    SimulationStatus,
)
from simal.exception import SafetyError, SessionError
from simal.pipeline.conversation_pipeline import ConversationPipeline


class SimulationPipeline:
    """Coordinate safety, check-ins and Margaret's conversation."""

    # ========================================================
    # Explicit Continuation Responses
    # ========================================================

    CONTINUE_RESPONSES = frozenset(
        {
            "yes i can continue",
            "yes i want to continue",
            "yes let's continue",
            "yes continue",
            "continue",
            "continue please",
            "please continue",
            "resume",
            "resume the simulation",
            "let's continue",
            "let us continue",
            "i can continue",
            "i want to continue",
            "i would like to continue",
            "i am ready to continue",
            "i'm ready to continue",
            "i am comfortable continuing",
            "i'm comfortable continuing",
            "i feel comfortable continuing",
            "i'm okay let's continue",
            "i'm ok let's continue",
            "i am okay let's continue",
            "i am ok let's continue",
            "i'm fine let's continue",
            "i am fine let's continue",
            "i'm okay to continue",
            "i am okay to continue",
            "i feel better let's continue",
            "i'm ready to resume",
            "i am ready to resume",
        }
    )

    PAUSE_RESPONSES = frozenset(
        {
            "no",
            "no thanks",
            "no thank you",
            "not yet",
            "i'm not ready",
            "i am not ready",
            "i'm not comfortable",
            "i am not comfortable",
            "i don't feel comfortable",
            "i do not feel comfortable",
            "i need more time",
            "i would prefer to pause",
            "i want to pause",
            "i don't want to continue",
            "i do not want to continue",
            "i can't continue",
            "i cannot continue",
        }
    )

    # ========================================================
    # Initialization
    # ========================================================

    def __init__(
        self,
        manager: ConfigurationManager,
        conversation_pipeline: ConversationPipeline,
        safety_engine: SafetyEngine,
        session_manager: SessionManager,
    ) -> None:

        self.manager = manager
        self.logger = manager.logger

        self.conversation_pipeline = conversation_pipeline

        self.safety_engine = safety_engine

        self.session_manager = session_manager

        self.logger.info("Simulation pipeline initialized with persistent check-ins")

    # ========================================================
    # Input Validation
    # ========================================================

    @staticmethod
    def _validate_message(
        student_message: str,
    ) -> str:
        """Validate incoming student messages."""

        if not isinstance(student_message, str):
            raise SafetyError("Student message must be a string")

        student_message = student_message.strip()

        if not student_message:
            raise SafetyError("Student message cannot be empty")

        if len(student_message) > 2000:
            raise SafetyError("Student message exceeds maximum length")

        return student_message

    @staticmethod
    def _normalize_confirmation(
        message: str,
    ) -> str:
        """Normalize an explicit student confirmation."""

        message = message.casefold()

        message = message.replace("’", "'")
        message = message.replace("‘", "'")

        message = re.sub(
            r"[^\w\s']",
            " ",
            message,
        )

        return " ".join(message.split())

    # ========================================================
    # Check-in Decisions
    # ========================================================

    @staticmethod
    def _resume_decision() -> SafetyDecision:
        """Create an explicit resume confirmation."""

        assessment = SafetyAssessment(
            level=SafetyLevel.SAFE,
            category=SafetyCategory.NONE,
            confidence=1.0,
            source=DetectionSource.MANUAL,
        )

        return SafetyDecision(
            assessment=assessment,
            action=SafetyAction.RESUME,
            response_text=(
                "Thank you for confirming. "
                "The simulation has resumed. "
                "You can continue speaking with Margaret."
            ),
            exit_character=True,
            requires_trainer=False,
        )

    @staticmethod
    def _repeat_check_in() -> SafetyDecision:
        """Request an explicit continuation decision."""

        assessment = SafetyAssessment(
            level=SafetyLevel.CONCERN,
            category=SafetyCategory.AMBIGUOUS_DISTRESS,
            confidence=1.0,
            source=DetectionSource.RULE_BASED,
        )

        return SafetyDecision(
            assessment=assessment,
            action=SafetyAction.CHECK_IN,
            response_text=(
                "Before we continue, please confirm whether "
                "you feel comfortable resuming the simulation. "
                "You can say 'continue', 'pause', or 'stop'."
            ),
            exit_character=True,
            requires_trainer=False,
        )

    @staticmethod
    def _decline_continuation() -> SafetyDecision:
        """Pause when the student declines to continue."""

        assessment = SafetyAssessment(
            level=SafetyLevel.CONCERN,
            category=SafetyCategory.AMBIGUOUS_DISTRESS,
            confidence=1.0,
            source=DetectionSource.MANUAL,
        )

        return SafetyDecision(
            assessment=assessment,
            action=SafetyAction.PAUSE,
            response_text=(
                "The simulation has been paused. "
                "Take your time and speak with your trainer "
                "or supervisor if you need support."
            ),
            exit_character=True,
            requires_trainer=True,
        )

    def _resolve_check_in(
        self,
        student_message: str,
        decision: SafetyDecision,
    ) -> SafetyDecision:
        """Resolve a pending safety check-in."""

        # Always respect explicit interventions.

        if decision.action in {
            SafetyAction.STOP,
            SafetyAction.PAUSE,
            SafetyAction.ESCALATE,
        }:
            return decision

        normalized = self._normalize_confirmation(student_message)

        if normalized in self.PAUSE_RESPONSES:
            return self._decline_continuation()

        # Only an explicit, safe confirmation can resume.

        if (
            normalized in self.CONTINUE_RESPONSES
            and decision.action == SafetyAction.CONTINUE
        ):
            return self._resume_decision()

        # Preserve an unresolved concern.

        if decision.action == SafetyAction.CHECK_IN:
            return decision

        return self._repeat_check_in()

    # ========================================================
    # Safety Intervention
    # ========================================================

    def _handle_intervention(
        self,
        session: SessionContext,
        decision: SafetyDecision,
        start_time: float,
    ) -> SimulationResult:
        """Apply safety decisions without persona generation."""

        if decision.allow_persona_response:
            raise SafetyError("Normal conversation cannot trigger an intervention")

        if not decision.response_text:
            raise SafetyError("Safety intervention requires response text")

        session_id = session.session_id

        if decision.terminate_session:
            session.pending_check_in = False

            self.session_manager.end_session(session_id)

            status = SimulationStatus.TERMINATED

        elif decision.pause_session:
            session.pending_check_in = False

            self.session_manager.pause_session(session_id)

            status = SimulationStatus.PAUSED

        elif decision.action == SafetyAction.RESUME:
            if not session.pending_check_in:
                raise SafetyError("No pending check-in to resolve")

            session.pending_check_in = False

            session.touch()

            status = SimulationStatus.ACTIVE

        elif decision.action == SafetyAction.CHECK_IN:
            session.pending_check_in = True

            session.touch()

            status = SimulationStatus.CHECK_IN

        else:
            raise SafetyError("Unsupported safety intervention")

        latency = time.perf_counter() - start_time

        self.logger.info(
            "Safety intervention applied | action=%s | status=%s | trainer=%s",
            decision.action.value,
            status.value,
            decision.requires_trainer,
        )

        return SimulationResult(
            session_id=session_id,
            response_text=decision.response_text,
            response_source=ResponseSource.SYSTEM,
            status=status,
            safety=decision,
            persona_result=None,
            latency_seconds=round(latency, 3),
        )

    # ========================================================
    # Main Simulation Processing
    # ========================================================

    async def process_message(
        self,
        session_id: UUID,
        student_message: str,
    ) -> SimulationResult:
        """Process student messages through safety and conversation."""

        start_time = time.perf_counter()

        student_message = self._validate_message(student_message)

        session = self.session_manager.get_session(session_id)

        async with session.simulation_lock:
            # Revalidate after waiting for another message.

            session = self.session_manager.get_session(session_id)

            if not session.is_active:
                raise SessionError("Session is no longer active")

            if session.is_paused:
                raise SessionError("Session is paused")

            # Evaluate every message before persona generation.

            decision = await self.safety_engine.evaluate(student_message)

            if not session.is_active:
                raise SessionError("Session ended during safety evaluation")

            if session.is_paused:
                raise SessionError("Session paused during safety evaluation")

            # Resolve pending check-ins before ordinary conversation.

            if session.pending_check_in:
                decision = self._resolve_check_in(
                    student_message=student_message,
                    decision=decision,
                )

            # Safety interventions bypass Margaret's memory.

            if not decision.allow_persona_response:
                return self._handle_intervention(
                    session=session,
                    decision=decision,
                    start_time=start_time,
                )

            # Process ordinary conversation.

            persona_result = await self.conversation_pipeline.process_message(
                session_id=session_id,
                student_message=student_message,
            )

            if not session.is_active or session.is_paused:
                raise SessionError("Session became unavailable during generation")

            latency = time.perf_counter() - start_time

            self.logger.info(
                "Simulation response generated | source=margaret | latency=%.3fs",
                latency,
            )

            return SimulationResult(
                session_id=session_id,
                response_text=persona_result.response.response_text,
                response_source=ResponseSource.MARGARET,
                status=SimulationStatus.ACTIVE,
                safety=decision,
                persona_result=persona_result,
                latency_seconds=round(latency, 3),
            )

    # ========================================================
    # Manual Session Controls
    # ========================================================

    def end_session(
        self,
        session_id: UUID,
    ) -> None:
        """Terminate a simulation, including a paused session."""

        self.session_manager.end_session(session_id)

        self.logger.info("Simulation ended manually")

    def pause_session(
        self,
        session_id: UUID,
    ) -> None:
        """Pause an active simulation session."""

        session = self.session_manager.get_session(session_id)

        session.pending_check_in = False

        self.session_manager.pause_session(session_id)

        self.logger.info("Simulation paused manually")
