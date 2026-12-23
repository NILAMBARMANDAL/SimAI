import time
from uuid import UUID

from simal.components.safety_engine import SafetyEngine
from simal.components.session_manager import SessionManager
from simal.config.configuration import ConfigurationManager
from simal.entity.safety_entity import SafetyDecision
from simal.entity.simulation_entity import (
    ResponseSource,
    SimulationResult,
    SimulationStatus,
)
from simal.exception import SafetyError, SessionError
from simal.pipeline.conversation_pipeline import ConversationPipeline


class SimulationPipeline:
    """Coordinate safety evaluation and Margaret's conversation."""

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

        self.logger.info("Simulation pipeline initialized with safety enforcement")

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

    # ========================================================
    # Safety Intervention
    # ========================================================

    def _handle_intervention(
        self,
        session_id: UUID,
        decision: SafetyDecision,
        start_time: float,
    ) -> SimulationResult:
        """Apply safety decisions without persona generation."""

        if decision.allow_persona_response:
            raise SafetyError("Normal conversation cannot trigger an intervention")

        if not decision.response_text:
            raise SafetyError("Safety intervention requires response text")

        if decision.terminate_session:
            self.session_manager.end_session(session_id)

            status = SimulationStatus.TERMINATED

        elif decision.pause_session:
            self.session_manager.pause_session(session_id)

            status = SimulationStatus.PAUSED

        else:
            status = SimulationStatus.CHECK_IN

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
        """Process student input through safety and conversation."""

        start_time = time.perf_counter()

        student_message = self._validate_message(student_message)

        session = self.session_manager.get_session(session_id)

        if not session.is_active:
            raise SessionError("Session is no longer active")

        if session.is_paused:
            raise SessionError("Session is paused")

        # Evaluate safety before Margaret receives the message.

        decision = await self.safety_engine.evaluate(student_message)

        # Recheck session availability after asynchronous evaluation.

        if not session.is_active:
            raise SessionError("Session ended during safety evaluation")

        if session.is_paused:
            raise SessionError("Session paused during safety evaluation")

        # Prevent distress messages from entering
        # Margaret's persona and conversation memory.

        if not decision.allow_persona_response:
            return self._handle_intervention(
                session_id=session_id,
                decision=decision,
                start_time=start_time,
            )

        # Process ordinary conversation through the existing pipeline.

        persona_result = await self.conversation_pipeline.process_message(
            session_id=session_id,
            student_message=student_message,
        )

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
        """Terminate a simulation session."""

        self.session_manager.end_session(session_id)

        self.logger.info("Simulation ended manually")

    def pause_session(
        self,
        session_id: UUID,
    ) -> None:
        """Pause a simulation session."""

        self.session_manager.pause_session(session_id)

        self.logger.info("Simulation paused manually")
