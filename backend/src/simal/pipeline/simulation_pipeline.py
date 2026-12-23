import re
import time
from uuid import UUID

from simal.components.feedback_engine import FeedbackEngine
from simal.components.safety_engine import SafetyEngine
from simal.components.session_manager import (
    SessionContext,
    SessionManager,
)
from simal.config.configuration import ConfigurationManager
from simal.entity.feedback_entity import (
    CompletionReason,
    FeedbackResult,
)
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
from simal.pipeline.feedback_pipeline import FeedbackPipeline


class SimulationPipeline:
    """Coordinate safety, conversation and educational feedback."""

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
        feedback_pipeline: FeedbackPipeline | None = None,
    ) -> None:

        self.manager = manager

        self.logger = manager.logger

        self.conversation_pipeline = conversation_pipeline

        self.safety_engine = safety_engine

        self.session_manager = session_manager

        if feedback_pipeline is None:
            feedback_engine = FeedbackEngine(
                manager=manager,
                llm_service=safety_engine.llm_service,
            )

            feedback_pipeline = FeedbackPipeline(
                manager=manager,
                session_manager=session_manager,
                feedback_engine=feedback_engine,
            )

        if feedback_pipeline.session_manager is not session_manager:
            raise ValueError(
                "Feedback and simulation must share the same session manager"
            )

        self.feedback_pipeline = feedback_pipeline

        self.logger.info("Simulation pipeline initialized with safety and feedback")

    # ========================================================
    # Input Validation
    # ========================================================

    @staticmethod
    def _validate_message(
        student_message: str,
    ) -> str:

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
        """Resolve an existing student wellbeing check-in."""

        if decision.action in {
            SafetyAction.STOP,
            SafetyAction.PAUSE,
            SafetyAction.ESCALATE,
        }:
            return decision

        normalized = self._normalize_confirmation(student_message)

        if normalized in self.PAUSE_RESPONSES:
            return self._decline_continuation()

        if (
            normalized in self.CONTINUE_RESPONSES
            and decision.action == SafetyAction.CONTINUE
        ):
            return self._resume_decision()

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
        """Handle non-terminal safety interventions."""

        if not decision.response_text:
            raise SafetyError("Safety intervention requires a response")

        if decision.pause_session:
            session.pending_check_in = False

            self.session_manager.pause_session(session.session_id)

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
            "Safety intervention applied | action=%s | status=%s",
            decision.action.value,
            status.value,
        )

        return SimulationResult(
            session_id=session.session_id,
            response_text=decision.response_text,
            response_source=ResponseSource.SYSTEM,
            status=status,
            safety=decision,
            persona_result=None,
            feedback=None,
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
        """Process student input through the complete simulation."""

        start_time = time.perf_counter()

        student_message = self._validate_message(student_message)

        session = self.session_manager.get_session(session_id)

        async with session.simulation_lock:
            session = self.session_manager.get_session(session_id)

            if not session.is_active:
                raise SessionError("Session is no longer active")

            if session.is_paused:
                raise SessionError("Session is paused")

            decision = await self.safety_engine.evaluate(student_message)

            if not session.is_active:
                raise SessionError("Session ended during safety evaluation")

            if session.is_paused:
                raise SessionError("Session paused during safety evaluation")

            if session.pending_check_in:
                decision = self._resolve_check_in(
                    student_message=student_message,
                    decision=decision,
                )

            # Capture memory before terminating the session.

            if decision.terminate_session:
                snapshot = await self.feedback_pipeline.capture_and_terminate(session)

            elif not decision.allow_persona_response:
                return self._handle_intervention(
                    session=session,
                    decision=decision,
                    start_time=start_time,
                )

            else:
                persona_result = await self.conversation_pipeline.process_message(
                    session_id=session_id,
                    student_message=student_message,
                )

                if not session.is_active or session.is_paused:
                    raise SessionError("Session became unavailable during generation")

                latency = time.perf_counter() - start_time

                return SimulationResult(
                    session_id=session_id,
                    response_text=(persona_result.response.response_text),
                    response_source=ResponseSource.MARGARET,
                    status=SimulationStatus.ACTIVE,
                    safety=decision,
                    persona_result=persona_result,
                    feedback=None,
                    latency_seconds=round(latency, 3),
                )

        # The simulation lock is released before feedback generation.

        feedback = await self.feedback_pipeline.generate_from_snapshot(
            snapshot=snapshot,
            completion_reason=CompletionReason.STUDENT_ENDED,
        )

        latency = time.perf_counter() - start_time

        self.logger.info(
            "Simulation completed with feedback | turns=%d | latency=%.3fs",
            feedback.total_turns,
            latency,
        )

        return SimulationResult(
            session_id=session_id,
            response_text=decision.response_text,
            response_source=ResponseSource.SYSTEM,
            status=SimulationStatus.TERMINATED,
            safety=decision,
            persona_result=None,
            feedback=feedback,
            latency_seconds=round(latency, 3),
        )

    # ========================================================
    # Manual Completion With Feedback
    # ========================================================

    async def complete_session(
        self,
        session_id: UUID,
        completion_reason: CompletionReason = (CompletionReason.STUDENT_ENDED),
    ) -> FeedbackResult:
        """Complete a simulation through the End Session button."""

        return await self.feedback_pipeline.complete_session(
            session_id=session_id,
            completion_reason=completion_reason,
        )

    # ========================================================
    # Manual Session Controls
    # ========================================================

    def end_session(
        self,
        session_id: UUID,
    ) -> None:
        """Dispose of a session without generating feedback."""

        self.session_manager.end_session(session_id)

        self.logger.info("Simulation disposed without feedback")

    def pause_session(
        self,
        session_id: UUID,
    ) -> None:
        """Pause an active simulation."""

        session = self.session_manager.get_session(session_id)

        session.pending_check_in = False

        self.session_manager.pause_session(session_id)

        self.logger.info("Simulation paused manually")
