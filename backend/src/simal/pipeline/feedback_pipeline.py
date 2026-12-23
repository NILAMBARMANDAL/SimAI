from uuid import UUID

from simal.components.feedback_engine import FeedbackEngine
from simal.components.session_manager import (
    SessionContext,
    SessionManager,
)
from simal.config.configuration import ConfigurationManager
from simal.entity.feedback_entity import (
    CompletionReason,
    FeedbackResult,
)
from simal.entity.memory_entity import ConversationMemory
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
    # Session Snapshot
    # ========================================================

    async def capture_and_terminate(
        self,
        session: SessionContext,
    ) -> ConversationMemory:
        """Capture memory while the caller holds simulation_lock."""

        session_id = session.session_id

        current_session = self.session_manager.sessions.get(session_id)

        if current_session is not session:
            raise SessionError("Session is no longer available")

        if not session.is_active:
            raise SessionError("Session is no longer active")

        if not session.simulation_lock.locked():
            raise SessionError("Session completion requires the simulation lock")

        async with session.lock:
            if (
                self.session_manager.sessions.get(session_id) is not session
                or not session.is_active
            ):
                raise SessionError("Session became unavailable during completion")

            snapshot = session.memory_manager.memory.model_copy(deep=True)

            session.pending_check_in = False

            self.session_manager.end_session(session_id)

        self.logger.info(
            "Session snapshot captured | turns=%d",
            snapshot.current_turn,
        )

        return snapshot

    # ========================================================
    # Feedback Generation
    # ========================================================

    async def generate_from_snapshot(
        self,
        snapshot: ConversationMemory,
        completion_reason: CompletionReason,
    ) -> FeedbackResult:
        """Generate feedback from isolated conversation memory."""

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

            self.logger.info("Temporary feedback snapshot cleared")

    # ========================================================
    # Public Session Completion
    # ========================================================

    async def complete_session(
        self,
        session_id: UUID,
        completion_reason: CompletionReason = (CompletionReason.COMPLETED),
    ) -> FeedbackResult:
        """Complete a session and return educational feedback."""

        session = self.session_manager.sessions.get(session_id)

        if session is None:
            raise SessionError("Session not found or already completed")

        async with session.simulation_lock:
            snapshot = await self.capture_and_terminate(session)

        return await self.generate_from_snapshot(
            snapshot=snapshot,
            completion_reason=completion_reason,
        )
