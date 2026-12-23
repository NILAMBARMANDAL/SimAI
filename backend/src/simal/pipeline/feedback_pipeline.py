from uuid import UUID

from simal.components.feedback_engine import FeedbackEngine
from simal.components.session_manager import SessionManager
from simal.config.configuration import ConfigurationManager
from simal.entity.feedback_entity import (
    CompletionReason,
    FeedbackResult,
)
from simal.exception import SessionError


class FeedbackPipeline:
    """Coordinate session completion and educational feedback."""

    def __init__(
        self,
        manager: ConfigurationManager,
        session_manager: SessionManager,
        feedback_engine: FeedbackEngine,
    ) -> None:

        self.manager = manager
        self.logger = manager.logger

        self.session_manager = session_manager
        self.feedback_engine = feedback_engine

        self.logger.info("Feedback completion pipeline initialized")

    # ========================================================
    # Session Completion
    # ========================================================

    async def complete_session(
        self,
        session_id: UUID,
        completion_reason: CompletionReason = (CompletionReason.COMPLETED),
    ) -> FeedbackResult:
        """Capture conversation history and generate feedback."""

        session = self.session_manager.sessions.get(session_id)

        if session is None:
            raise SessionError("Session not found or already completed")

        async with session.simulation_lock:
            current_session = self.session_manager.sessions.get(session_id)

            if current_session is not session:
                raise SessionError("Session is no longer available")

            if not session.is_active:
                raise SessionError("Session is no longer active")

            async with session.lock:
                # Preserve conversation before session cleanup.

                snapshot = session.memory_manager.memory.model_copy(deep=True)

                total_turns = snapshot.current_turn

                self.session_manager.end_session(session_id)

        self.logger.info(
            "Session completed | reason=%s | turns=%d",
            completion_reason.value,
            total_turns,
        )

        try:
            result = await self.feedback_engine.generate(
                memory=snapshot,
                completion_reason=completion_reason,
            )

            self.logger.info(
                "Final feedback generated | source=%s | evaluated_turns=%d",
                result.source.value,
                result.evaluated_turns,
            )

            return result

        finally:
            snapshot.recent_turns.clear()

            snapshot.memories.clear()

            snapshot.conversation_summary = None

            self.logger.info("Temporary feedback conversation snapshot cleared")
