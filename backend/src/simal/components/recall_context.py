import re

from simal.components.session_manager import SessionContext
from simal.entity.conversation_entity import MemoryType
from simal.entity.memory_entity import (
    MemoryRecord,
    RecallResult,
    RecallState,
)


class RecallContextBuilder:
    """Identify recall questions and prepare simulated recall."""

    # ========================================================
    # Recall Question Detection
    # ========================================================

    @staticmethod
    def detect_memory_type(
        student_message: str,
    ) -> MemoryType | None:
        """Detect explicit questions about remembered facts."""

        message = student_message.casefold().strip()

        name_patterns = [
            r"\bremember my name\b",
            r"\bwhat is my name\b",
            r"\bwhat's my name\b",
            r"\bwhat was my name\b",
            r"\bwho am i\b",
            r"\bdo you know my name\b",
            r"\bwhat did i say my name was\b",
        ]

        promise_patterns = [
            r"\bwhat did i promise\b",
            r"\bremember what i promised\b",
            r"\bwhat was my promise\b",
            r"\bwhat did i say i would bring\b",
            r"\bwhat was i going to bring\b",
            r"\bwhen did i say i would bring\b",
            r"\bremember my promise\b",
            r"\bwhat did i promise to bring\b",
        ]

        for pattern in name_patterns:
            if re.search(pattern, message):
                return MemoryType.STUDENT_NAME

        for pattern in promise_patterns:
            if re.search(pattern, message):
                return MemoryType.PROMISE

        return None

    # ========================================================
    # Memory Retrieval
    # ========================================================

    @staticmethod
    def get_relevant_memory(
        session: SessionContext,
        memory_type: MemoryType,
    ) -> MemoryRecord | None:
        """Retrieve the latest matching factual memory."""

        records = session.memory_manager.get_memories(memory_type=memory_type)

        if not records:
            return None

        return records[-1]

    # ========================================================
    # Recall Generation
    # ========================================================

    def generate_recall(
        self,
        session: SessionContext,
        student_message: str,
    ) -> RecallResult | None:
        """Generate recall only for relevant memory questions."""

        memory_type = self.detect_memory_type(student_message)

        if memory_type is None:
            return None

        record = self.get_relevant_memory(
            session=session,
            memory_type=memory_type,
        )

        if record is None:
            return None

        return session.recall_engine.recall(record.memory_id)

    # ========================================================
    # Recall Instructions
    # ========================================================

    @staticmethod
    def build_recall_instructions(
        recall: RecallResult,
    ) -> dict:
        """Build recall instructions without exposing hidden facts."""

        state = recall.recall_state

        instructions = {
            RecallState.ACCURATE: (
                "You remember this information accurately. "
                "Answer naturally using the recalled value. "
                "Preserve exact names and timing."
            ),
            RecallState.UNCERTAIN: (
                "You remember the information but feel "
                "slightly uncertain. Use natural hesitation "
                "or ask for gentle confirmation."
            ),
            RecallState.PARTIAL: (
                "You remember only part of the information. "
                "Use only the supplied fragment. "
                "Ask the student to help you remember."
            ),
            RecallState.CONFUSED: (
                "You have confused this detail with another "
                "ordinary detail. Express the recalled value "
                "as an uncertain guess. Invite correction. "
                "Do not present it as a confirmed fact."
            ),
            RecallState.FORGOTTEN: (
                "You cannot currently remember this detail. "
                "Politely ask the student to remind you. "
                "Do not invent an answer."
            ),
        }

        return {
            "memory_type": recall.memory_type.value,
            "recall_state": state.value,
            "recalled_value": recall.recalled_value,
            "instruction": instructions[state],
            "allow_memory_update": False,
        }

    # ========================================================
    # Reminder Detection
    # ========================================================

    @staticmethod
    def detect_reminder(
        session: SessionContext,
        student_message: str,
    ) -> MemoryRecord | None:
        """Recognize explicit corrections after imperfect recall."""

        memory_manager = session.memory_manager

        message = student_message.casefold().strip()

        reminder_patterns = [
            r"\bactually\b",
            r"\bremember\b",
            r"\bmy name is\b",
            r"\bit was\b",
            r"\bi promised\b",
            r"\bi said\b",
            r"\bthat's right\b",
            r"\bthat is right\b",
            r"\byes\b",
            r"\bno\b",
        ]

        if not any(re.search(pattern, message) for pattern in reminder_patterns):
            return None

        records = memory_manager.get_memories()

        eligible_records = [
            record
            for record in records
            if not record.protected
            and record.memory_type
            in {
                MemoryType.STUDENT_NAME,
                MemoryType.PROMISE,
            }
            and record.previous_recall
            in {
                RecallState.CONFUSED,
                RecallState.FORGOTTEN,
                RecallState.PARTIAL,
                RecallState.UNCERTAIN,
            }
            and record.last_recalled_turn is not None
            and (memory_manager.memory.current_turn - record.last_recalled_turn) <= 2
            and (
                record.last_reinforced_turn is None
                or record.last_reinforced_turn < record.last_recalled_turn
            )
        ]

        eligible_records.sort(
            key=lambda record: record.last_recalled_turn,
            reverse=True,
        )

        for record in eligible_records:
            value = record.value.casefold()

            if record.memory_type == MemoryType.STUDENT_NAME:
                name_pattern = rf"\b{re.escape(value)}\b"

                if re.search(name_pattern, message):
                    return record

            if record.memory_type == MemoryType.PROMISE:
                known_items = [
                    "warm towel",
                    "cup of tea",
                    "warm tea",
                    "glass of water",
                    "blanket",
                    "cardigan",
                ]

                for item in known_items:
                    if item in value and item in message:
                        negated_item = re.search(
                            rf"\b(?:not|never|no)\s+"
                            rf"(?:a\s+)?{re.escape(item)}\b",
                            message,
                        )

                        if not negated_item:
                            return record

        return None
