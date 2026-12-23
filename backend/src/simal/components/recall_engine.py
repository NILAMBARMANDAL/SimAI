import random
import re
from uuid import UUID

from simal.components.memory_manager import MemoryManager
from simal.entity.conversation_entity import MemoryType
from simal.entity.memory_entity import (
    MemoryRecord,
    RecallResult,
    RecallState,
)
from simal.exception import MemoryErrorSimAl


class RecallEngine:
    """Simulate imperfect recall while preserving factual memory."""

    def __init__(
        self,
        memory_manager: MemoryManager,
        seed: int | None = None,
    ) -> None:

        self.memory_manager = memory_manager

        self.memory = memory_manager.memory

        self.config = memory_manager.recall_config

        self.logger = memory_manager.logger

        self.random = random.Random(seed)

        self.logger.info("Simulated recall engine initialized")

    # ========================================================
    # Memory Decay
    # ========================================================

    def calculate_effective_strength(
        self,
        record: MemoryRecord,
    ) -> float:
        """Calculate recall strength after time-based decay."""

        if record.protected:
            return 1.0

        reference_turn = (
            record.last_reinforced_turn
            if record.last_reinforced_turn is not None
            else record.created_turn
        )

        elapsed_turns = max(
            0,
            self.memory.current_turn - reference_turn,
        )

        decay_turns = max(
            0,
            elapsed_turns - self.config.decay_after_turns,
        )

        decay_amount = decay_turns * self.config.decay_per_turn

        effective_strength = max(
            self.config.minimum_strength,
            record.recall_strength - decay_amount,
        )

        return round(effective_strength, 4)

    # ========================================================
    # Recall Error Probability
    # ========================================================

    def calculate_error_probability(
        self,
        strength: float,
    ) -> float:
        """Calculate the probability of imperfect recall."""

        if not 0.0 <= strength <= 1.0:
            raise MemoryErrorSimAl("Recall strength must be between 0 and 1")

        probability = min(
            self.config.max_error_probability,
            1.0 - strength,
        )

        return round(probability, 4)

    # ========================================================
    # Forgetfulness Cooldown
    # ========================================================

    def _cooldown_active(self) -> bool:
        """Prevent repeated imperfect recall in nearby turns."""

        last_turn = self.memory.last_forgetful_turn

        if last_turn is None:
            return False

        elapsed_turns = self.memory.current_turn - last_turn

        return elapsed_turns <= self.config.forgetfulness_cooldown

    # ========================================================
    # Reminder Protection
    # ========================================================

    def _requires_guaranteed_recall(
        self,
        record: MemoryRecord,
    ) -> bool:
        """Ensure accurate recall after a confirmed reminder."""

        if not self.config.guaranteed_recall_after_reminder:
            return False

        if record.last_reinforced_turn is None:
            return False

        if record.last_recalled_turn is None:
            return True

        return record.last_reinforced_turn > record.last_recalled_turn

    # ========================================================
    # Recall State Selection
    # ========================================================

    def _select_imperfect_state(self) -> RecallState:
        """Select a configured imperfect recall state."""

        distribution = self.config.error_distribution

        states = [
            RecallState.UNCERTAIN,
            RecallState.PARTIAL,
            RecallState.CONFUSED,
            RecallState.FORGOTTEN,
        ]

        weights = [
            distribution.uncertain,
            distribution.partial,
            distribution.confused,
            distribution.forgotten,
        ]

        return self.random.choices(
            population=states,
            weights=weights,
            k=1,
        )[0]

    # ========================================================
    # Partial Recall Generation
    # ========================================================

    @staticmethod
    def _generate_partial_value(
        record: MemoryRecord,
    ) -> str:
        """Return a limited fragment of a factual memory."""

        value = record.value.strip()

        if record.memory_type == MemoryType.STUDENT_NAME:
            return f"A name beginning with {value[0].upper()}"

        words = value.split()

        if len(words) == 1:
            return f"Something beginning with {value[0].upper()}"

        word_count = max(
            1,
            len(words) // 2,
        )

        return " ".join(words[:word_count])

    # ========================================================
    # Confused Recall Generation
    # ========================================================

    def _generate_confused_value(
        self,
        record: MemoryRecord,
    ) -> str | None:
        """Generate a plausible, low-stakes fictional confusion."""

        if record.protected:
            return None

        value = record.value

        if record.memory_type == MemoryType.PROMISE:
            substitutions = {
                "warm towel": "warm cup of tea",
                "cup of tea": "glass of water",
                "warm tea": "warm towel",
                "blanket": "cardigan",
            }

            for original, replacement in substitutions.items():
                pattern = rf"\b{re.escape(original)}\b"

                if re.search(
                    pattern,
                    value,
                    flags=re.IGNORECASE,
                ):
                    return re.sub(
                        pattern,
                        replacement,
                        value,
                        count=1,
                        flags=re.IGNORECASE,
                    )

        if record.memory_type == MemoryType.STUDENT_NAME:
            name_alternatives = {
                "alex": ["Alice", "Alan"],
                "sam": ["Sarah", "Simon"],
                "emma": ["Emily", "Ella"],
                "john": ["James", "Jack"],
                "sarah": ["Sally", "Susan"],
            }

            alternatives = name_alternatives.get(value.casefold())

            if alternatives:
                return self.random.choice(alternatives)

        return None

    # ========================================================
    # Recall Value Construction
    # ========================================================

    def _build_recalled_value(
        self,
        record: MemoryRecord,
        state: RecallState,
    ) -> tuple[RecallState, str | None]:
        """Construct the value presented during simulated recall."""

        if state == RecallState.ACCURATE:
            return state, record.value

        if state == RecallState.UNCERTAIN:
            return state, record.value

        if state == RecallState.PARTIAL:
            return (
                state,
                self._generate_partial_value(record),
            )

        if state == RecallState.CONFUSED:
            confused_value = self._generate_confused_value(record)

            if (
                confused_value
                and len(confused_value) <= 200
                and confused_value != record.value
            ):
                return state, confused_value

            return (
                RecallState.UNCERTAIN,
                record.value,
            )

        if state == RecallState.FORGOTTEN:
            return state, None

        raise MemoryErrorSimAl("Unsupported recall state")

    # ========================================================
    # Main Recall Method
    # ========================================================

    def recall(
        self,
        memory_id: UUID,
    ) -> RecallResult:
        """Recall a factual memory with simulated uncertainty."""

        record = self.memory_manager.get_memory_by_id(memory_id)

        effective_strength = self.calculate_effective_strength(record)

        if (
            record.protected
            or not self.config.enabled
            or self._requires_guaranteed_recall(record)
            or self._cooldown_active()
        ):
            state = RecallState.ACCURATE

        else:
            error_probability = self.calculate_error_probability(effective_strength)

            if self.random.random() < error_probability:
                state = self._select_imperfect_state()

            else:
                state = RecallState.ACCURATE

        state, recalled_value = self._build_recalled_value(
            record=record,
            state=state,
        )

        result = RecallResult(
            memory_id=record.memory_id,
            memory_type=record.memory_type,
            actual_value=record.value,
            recalled_value=recalled_value,
            recall_state=state,
            recall_strength=effective_strength,
            protected=record.protected,
        )

        record.recall_count += 1

        record.last_recalled_turn = self.memory.current_turn

        record.previous_recall = state

        if state != RecallState.ACCURATE:
            self.memory.last_forgetful_turn = self.memory.current_turn

        self.logger.info(
            "Memory recall completed | category=%s | state=%s | strength=%.2f",
            record.memory_type.value,
            state.value,
            effective_strength,
        )

        return result
