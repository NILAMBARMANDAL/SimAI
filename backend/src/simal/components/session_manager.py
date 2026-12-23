import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from uuid import UUID

from simal.components.memory_manager import MemoryManager
from simal.components.recall_engine import RecallEngine
from simal.config.configuration import ConfigurationManager
from simal.exception import SessionError

# ============================================================
# Session Context
# ============================================================


@dataclass
class SessionContext:
    """Represent the components belonging to one session."""

    memory_manager: MemoryManager

    recall_engine: RecallEngine

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    is_active: bool = True

    is_paused: bool = False

    pending_check_in: bool = False

    simulation_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def session_id(self) -> UUID:
        """Return the unique session identifier."""

        return self.memory_manager.memory.session_id

    @property
    def created_at(self) -> datetime:
        """Return the session creation timestamp."""

        return self.memory_manager.memory.created_at

    @property
    def last_activity(self) -> datetime:
        """Return the most recent activity timestamp."""

        return self.memory_manager.memory.last_activity

    def touch(self) -> None:
        """Update the last activity timestamp."""

        self.memory_manager.memory.last_activity = datetime.now(timezone.utc)


# ============================================================
# Session Manager
# ============================================================


class SessionManager:
    """Manage isolated in-memory conversation sessions."""

    def __init__(
        self,
        manager: ConfigurationManager,
    ) -> None:

        self.manager = manager

        self.logger = manager.logger

        self.config = manager.config.session

        self.sessions: dict[UUID, SessionContext] = {}

        self.timeout = timedelta(minutes=self.config.timeout_minutes)

        self.max_sessions = self.config.max_sessions

        self.logger.info(
            "Session manager initialized | timeout=%d minutes | max_sessions=%d",
            self.config.timeout_minutes,
            self.max_sessions,
        )

    # ========================================================
    # Session Expiration
    # ========================================================

    def _is_expired(
        self,
        session: SessionContext,
    ) -> bool:
        """Determine whether a session has expired."""

        current_time = datetime.now(timezone.utc)

        inactive_duration = current_time - session.last_activity

        return inactive_duration >= self.timeout

    # ========================================================
    # Session Creation
    # ========================================================

    def create_session(
        self,
        seed: int | None = None,
    ) -> SessionContext:
        """Create an independent conversation session."""

        self.cleanup_expired_sessions()

        if len(self.sessions) >= self.max_sessions:
            raise SessionError("Maximum active session limit reached")

        memory_manager = MemoryManager(manager=self.manager)

        recall_engine = RecallEngine(
            memory_manager=memory_manager,
            seed=seed,
        )

        session = SessionContext(
            memory_manager=memory_manager,
            recall_engine=recall_engine,
        )

        self.sessions[session.session_id] = session

        self.logger.info(
            "New conversation session created | active_sessions=%d",
            len(self.sessions),
        )

        return session

    # ========================================================
    # Session Retrieval
    # ========================================================

    def get_session(
        self,
        session_id: UUID,
    ) -> SessionContext:
        """Retrieve an active conversation session."""

        session = self.sessions.get(session_id)

        if session is None:
            raise SessionError("Session not found")

        if not session.is_active:
            raise SessionError("Session is no longer active")

        if self._is_expired(session):
            self.end_session(session_id)

            raise SessionError("Session has expired")

        if session.is_paused:
            raise SessionError("Session is paused")

        session.touch()

        return session

    # ========================================================
    # Session Pause
    # ========================================================

    def pause_session(
        self,
        session_id: UUID,
    ) -> None:
        """Pause a session and prevent further roleplay."""

        session = self.sessions.get(session_id)

        if session is None or not session.is_active:
            raise SessionError("Active session not found")

        if self._is_expired(session):
            self.end_session(session_id)

            raise SessionError("Session has expired")

        session.is_paused = True

        session.touch()

        self.logger.info("Conversation session paused")

    # ========================================================
    # Session Termination
    # ========================================================

    def end_session(
        self,
        session_id: UUID,
    ) -> None:
        """Terminate a session and clear its conversation data."""

        session = self.sessions.pop(
            session_id,
            None,
        )

        if session is None:
            raise SessionError("Session not found")

        session.is_active = False

        memory = session.memory_manager.memory

        memory.memories.clear()

        memory.recent_turns.clear()

        memory.conversation_summary = None

        self.logger.info(
            "Conversation session terminated | remaining_sessions=%d",
            len(self.sessions),
        )

    # ========================================================
    # Expired Session Cleanup
    # ========================================================

    def cleanup_expired_sessions(self) -> int:
        """Remove expired conversation sessions."""

        expired_sessions = [
            session_id
            for session_id, session in self.sessions.items()
            if self._is_expired(session) and not session.lock.locked()
        ]

        for session_id in expired_sessions:
            self.end_session(session_id)

        if expired_sessions:
            self.logger.info(
                "Expired sessions removed | count=%d",
                len(expired_sessions),
            )

        return len(expired_sessions)

    # ========================================================
    # Session Statistics
    # ========================================================

    def get_statistics(self) -> dict:
        """Return session statistics without conversation data."""

        self.cleanup_expired_sessions()

        paused_sessions = sum(session.is_paused for session in self.sessions.values())

        return {
            "total_sessions": len(self.sessions),
            "active_sessions": (len(self.sessions) - paused_sessions),
            "paused_sessions": paused_sessions,
            "max_sessions": self.max_sessions,
            "timeout_minutes": self.config.timeout_minutes,
        }

    # ========================================================
    # Application Shutdown
    # ========================================================

    def close_all_sessions(self) -> None:
        """Terminate all sessions during application shutdown."""

        session_ids = list(self.sessions.keys())

        for session_id in session_ids:
            self.end_session(session_id)

        self.logger.info("All conversation sessions closed")
