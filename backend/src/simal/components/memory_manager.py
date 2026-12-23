from datetime import datetime, timezone
from uuid import UUID

from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import (
    MargaretResponse,
    MemoryType,
    MemoryUpdate,
)
from simal.entity.memory_entity import (
    ConversationMemory,
    ConversationTurn,
    MemoryPriority,
    MemoryRecord,
)
from simal.exception import MemoryErrorSimAl


class MemoryManager:
    """Manage factual conversation memory for one session."""

    def __init__(
        self,
        manager: ConfigurationManager,
        memory: ConversationMemory | None = None,
    ) -> None:

        self.manager = manager

        self.logger = manager.logger

        self.config = manager.params.memory

        self.recall_config = self.config.recall

        self.memory = memory if memory is not None else ConversationMemory()

        self.logger.info("Conversation memory manager initialized")

    # ========================================================
    # Internal Utilities
    # ========================================================

    @staticmethod
    def _normalize_text(value: str) -> str:
        """Normalize text for duplicate detection."""

        return " ".join(value.strip().casefold().split())

    def _update_activity(self) -> None:
        """Update the session's last activity timestamp."""

        self.memory.last_activity = datetime.now(timezone.utc)

    def _is_protected(
        self,
        memory_type: MemoryType,
    ) -> bool:
        """Determine whether a memory requires protection."""

        return memory_type.value in self.recall_config.protected_memory_types

    def _get_initial_strength(
        self,
        memory_type: MemoryType,
    ) -> float:
        """Return the initial configured recall strength."""

        if self._is_protected(memory_type):
            return 1.0

        return getattr(
            self.recall_config.initial_strength_by_type,
            memory_type.value,
            self.recall_config.initial_strength,
        )

    def _get_priority(
        self,
        memory_type: MemoryType,
    ) -> MemoryPriority:
        """Determine the importance of a memory."""

        if self._is_protected(memory_type):
            return MemoryPriority.CRITICAL

        if memory_type in {
            MemoryType.STUDENT_NAME,
            MemoryType.PROMISE,
            MemoryType.CONCERN,
        }:
            return MemoryPriority.HIGH

        return MemoryPriority.MEDIUM

    # ========================================================
    # Memory Retrieval
    # ========================================================

    def find_memory(
        self,
        memory_type: MemoryType,
        value: str,
    ) -> MemoryRecord | None:
        """Find a memory using its category and value."""

        normalized_value = self._normalize_text(value)

        for record in self.memory.memories:
            if (
                record.memory_type == memory_type
                and self._normalize_text(record.value) == normalized_value
            ):
                return record

        return None

    def get_memories(
        self,
        memory_type: MemoryType | None = None,
    ) -> list[MemoryRecord]:
        """Retrieve all memories or a specific category."""

        if memory_type is None:
            return list(self.memory.memories)

        return [
            record
            for record in self.memory.memories
            if record.memory_type == memory_type
        ]

    def get_memory_by_id(
        self,
        memory_id: UUID,
    ) -> MemoryRecord:
        """Retrieve a specific memory using its UUID."""

        for record in self.memory.memories:
            if record.memory_id == memory_id:
                return record

        raise MemoryErrorSimAl("Requested memory was not found")

    # ========================================================
    # Memory Capacity Management
    # ========================================================

    def _ensure_capacity(self) -> None:
        """Remove an eligible memory when capacity is reached."""

        if len(self.memory.memories) < self.config.max_memories:
            return

        removable = [record for record in self.memory.memories if not record.protected]

        if not removable:
            raise MemoryErrorSimAl("Memory capacity reached with protected records")

        priority_order = {
            MemoryPriority.LOW: 0,
            MemoryPriority.MEDIUM: 1,
            MemoryPriority.HIGH: 2,
            MemoryPriority.CRITICAL: 3,
        }

        record_to_remove = min(
            removable,
            key=lambda record: (
                priority_order[record.priority],
                record.recall_strength,
                record.created_turn,
            ),
        )

        self.memory.memories.remove(record_to_remove)

        self.logger.info("Memory capacity managed successfully")

    # ========================================================
    # Memory Creation
    # ========================================================

    def add_memory(
        self,
        memory_type: MemoryType,
        value: str,
    ) -> MemoryRecord:
        """Store a factual memory without duplicating it."""

        if not isinstance(value, str) or not value.strip():
            raise MemoryErrorSimAl("Memory value cannot be empty")

        if self.memory.current_turn < 1:
            raise MemoryErrorSimAl("Record a conversation turn before adding memory")

        value = value.strip()

        existing_memory = self.find_memory(
            memory_type=memory_type,
            value=value,
        )

        if existing_memory is not None:
            return existing_memory

        record = MemoryRecord(
            memory_type=memory_type,
            value=value,
            priority=self._get_priority(memory_type),
            recall_strength=self._get_initial_strength(memory_type),
            created_turn=self.memory.current_turn,
            protected=self._is_protected(memory_type),
        )

        self._ensure_capacity()

        self.memory.memories.append(record)

        self._update_activity()

        self.logger.info(
            "Memory record added | category=%s",
            memory_type.value,
        )

        return record

    # ========================================================
    # Memory Reinforcement
    # ========================================================

    def reinforce_memory(
        self,
        memory_id: UUID,
    ) -> MemoryRecord:
        """Increase recall strength after a confirmed reminder."""

        record = self.get_memory_by_id(memory_id)

        if record.protected:
            return record

        if record.last_reinforced_turn == self.memory.current_turn:
            return record

        new_strength = min(
            self.recall_config.maximum_strength,
            (record.recall_strength + self.recall_config.reinforcement_increment),
        )

        record.recall_strength = round(
            new_strength,
            4,
        )

        record.reinforcement_count += 1

        record.last_reinforced_turn = self.memory.current_turn

        self._update_activity()

        self.logger.info(
            "Memory reinforced | category=%s | count=%d",
            record.memory_type.value,
            record.reinforcement_count,
        )

        return record

    # ========================================================
    # Conversation History
    # ========================================================

    def record_turn(
        self,
        student_message: str,
        response: MargaretResponse,
    ) -> ConversationTurn:
        """Record one completed conversation exchange."""

        next_turn = self.memory.current_turn + 1

        turn = ConversationTurn(
            turn_number=next_turn,
            student_message=student_message,
            margaret_response=response.response_text,
            emotion=response.emotion,
            student_behavior=response.student_behavior,
            consent_status=response.consent_status,
        )

        self.memory.current_turn = next_turn

        self.memory.recent_turns.append(turn)

        if len(self.memory.recent_turns) > self.config.max_recent_turns:
            self.memory.recent_turns = self.memory.recent_turns[
                -self.config.max_recent_turns :
            ]

        self.memory.current_emotion = response.emotion

        self._update_activity()

        self.logger.info(
            "Conversation turn recorded | turn=%d",
            self.memory.current_turn,
        )

        return turn

    def get_recent_turns(
        self,
        limit: int | None = None,
    ) -> list[ConversationTurn]:
        """Retrieve recent conversation exchanges."""

        if limit is None:
            return list(self.memory.recent_turns)

        if limit <= 0:
            raise MemoryErrorSimAl("Conversation history limit must be positive")

        return list(self.memory.recent_turns[-limit:])

    # ========================================================
    # Structured Memory Updates
    # ========================================================

    def update_memories(
        self,
        updates: list[MemoryUpdate],
    ) -> list[MemoryRecord]:
        """Store validated memory proposals from the persona."""

        records = []

        for update in updates:
            record = self.add_memory(
                memory_type=update.memory_type,
                value=update.value,
            )

            records.append(record)

        return records

    # ========================================================
    # Memory Summary
    # ========================================================

    def get_memory_summary(self) -> str:
        """Build bounded factual context from stored memories."""

        if not self.memory.memories:
            return ""

        ordered_memories = sorted(
            self.memory.memories,
            key=lambda record: (
                record.protected,
                record.created_turn,
            ),
            reverse=True,
        )

        lines = []

        total_length = 0

        for record in ordered_memories:
            line = f"{record.memory_type.value}: {record.value}"

            required_length = len(line) + (1 if lines else 0)

            if total_length + required_length > self.config.max_summary_characters:
                continue

            lines.append(line)

            total_length += required_length

        return "\n".join(lines)

    # ========================================================
    # Memory Statistics
    # ========================================================

    def get_statistics(self) -> dict:
        """Return session memory statistics without dialogue."""

        return {
            "session_id": str(self.memory.session_id),
            "current_turn": self.memory.current_turn,
            "total_memories": len(self.memory.memories),
            "protected_memories": sum(
                record.protected for record in self.memory.memories
            ),
            "recent_turns": len(self.memory.recent_turns),
            "total_reinforcements": sum(
                record.reinforcement_count for record in self.memory.memories
            ),
            "current_emotion": (self.memory.current_emotion.value),
        }
