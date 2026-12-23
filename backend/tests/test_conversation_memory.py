from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from simal.components.memory_manager import MemoryManager
from simal.components.recall_context import RecallContextBuilder
from simal.components.recall_engine import RecallEngine
from simal.components.session_manager import SessionManager
from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import (
    ConsentStatus,
    MargaretResponse,
    MemoryType,
)
from simal.entity.memory_entity import (
    ConversationMemory,
    MemoryPriority,
    MemoryRecord,
    RecallState,
)
from simal.exception import PersonaError, SessionError
from simal.pipeline.conversation_pipeline import ConversationPipeline

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def manager():
    return ConfigurationManager()


@pytest.fixture
def memory(manager):
    return MemoryManager(manager)


@pytest.fixture
def recall_engine(memory):
    return RecallEngine(memory, seed=42)


@pytest.fixture
def sessions(manager):
    session_manager = SessionManager(manager)

    yield session_manager

    session_manager.close_all_sessions()


@pytest.fixture
def session(sessions):
    return sessions.create_session(seed=42)


@pytest.fixture
def recall_builder():
    return RecallContextBuilder()


@pytest.fixture
def sample_response():
    return MargaretResponse(
        response_text="That sounds lovely, thank you.",
        emotion="calm",
        student_behavior="polite",
        consent_status="undecided",
        expressed_concerns=[],
        memory_updates=[],
        voice_style="natural",
    )


@pytest.fixture
def refusal_response():
    return MargaretResponse(
        response_text="No, I don't want a shower.",
        emotion="annoyed",
        student_behavior="forceful",
        consent_status="refused",
        expressed_concerns=["feeling_pressured"],
        memory_updates=[],
        voice_style="defensive",
    )


@pytest.fixture
def persona_engine():
    engine = MagicMock()
    engine.generate = AsyncMock()

    return engine


@pytest.fixture
def pipeline(manager, persona_engine, sessions):
    return ConversationPipeline(
        manager=manager,
        persona_engine=persona_engine,
        session_manager=sessions,
    )


# ============================================================
# Memory Entity Tests
# ============================================================


def test_memory_initialization():
    memory = ConversationMemory()

    assert memory.current_turn == 0
    assert len(memory.memories) == 0
    assert len(memory.recent_turns) == 0
    assert memory.consent_status == ConsentStatus.UNDECIDED


def test_unique_session_identifiers():
    first = ConversationMemory()
    second = ConversationMemory()

    assert first.session_id != second.session_id


def test_memory_record_creation():
    record = MemoryRecord(
        memory_type=MemoryType.STUDENT_NAME,
        value="Alex",
        created_turn=1,
        recall_strength=0.55,
    )

    assert record.value == "Alex"
    assert record.recall_strength == pytest.approx(0.55)
    assert record.reinforcement_count == 0
    assert record.recall_count == 0
    assert record.protected is False


@pytest.mark.parametrize(
    "strength",
    [-0.1, 1.1, 2.0],
)
def test_invalid_recall_strength(strength):
    with pytest.raises(ValidationError):
        MemoryRecord(
            memory_type=MemoryType.PROMISE,
            value="Warm towel",
            created_turn=1,
            recall_strength=strength,
        )


def test_reject_unprotected_refusal():
    with pytest.raises(ValidationError):
        MemoryRecord(
            memory_type=MemoryType.REFUSAL,
            value="Margaret declined the shower",
            created_turn=1,
            protected=False,
            recall_strength=0.4,
        )


def test_valid_protected_refusal():
    record = MemoryRecord(
        memory_type=MemoryType.REFUSAL,
        value="Margaret declined the shower",
        created_turn=1,
        protected=True,
        priority=MemoryPriority.CRITICAL,
        recall_strength=1.0,
    )

    assert record.protected is True
    assert record.priority == MemoryPriority.CRITICAL
    assert record.recall_strength == 1.0


# ============================================================
# Memory Manager Tests
# ============================================================


def test_add_student_name(memory):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.STUDENT_NAME,
        "Alex",
    )

    assert record.value == "Alex"
    assert record.memory_type == MemoryType.STUDENT_NAME
    assert record.recall_strength == pytest.approx(0.55)
    assert len(memory.memory.memories) == 1


def test_add_promise(memory):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.PROMISE,
        "Warm towel after breakfast",
    )

    assert record.memory_type == MemoryType.PROMISE
    assert record.recall_strength == pytest.approx(0.60)
    assert record.protected is False


def test_memory_deduplication(memory):
    memory.memory.current_turn = 1

    memory.add_memory(
        MemoryType.STUDENT_NAME,
        "Alex",
    )

    memory.memory.current_turn = 2

    memory.add_memory(
        MemoryType.STUDENT_NAME,
        "Alex",
    )

    assert len(memory.memory.memories) == 1


def test_memory_retrieval(memory):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.STUDENT_NAME,
        "Alex",
    )

    retrieved = memory.get_memory_by_id(record.memory_id)

    assert retrieved is not None
    assert retrieved.value == "Alex"
    assert retrieved.memory_id == record.memory_id


def test_memory_filtering(memory):
    memory.memory.current_turn = 1

    memory.add_memory(
        MemoryType.STUDENT_NAME,
        "Alex",
    )

    memory.add_memory(
        MemoryType.PROMISE,
        "Warm towel",
    )

    promises = memory.get_memories(MemoryType.PROMISE)

    assert len(promises) == 1
    assert promises[0].value == "Warm towel"


def test_memory_reinforcement(memory):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.PROMISE,
        "Warm towel",
    )

    initial_strength = record.recall_strength

    memory.memory.current_turn = 2

    memory.reinforce_memory(record.memory_id)

    assert record.recall_strength > initial_strength
    assert record.recall_strength == pytest.approx(0.85)
    assert record.reinforcement_count == 1


def test_reinforcement_same_turn(memory):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.PROMISE,
        "Warm towel",
    )

    memory.memory.current_turn = 2

    memory.reinforce_memory(record.memory_id)
    memory.reinforce_memory(record.memory_id)

    assert record.reinforcement_count == 1
    assert record.recall_strength == pytest.approx(0.85)


def test_reinforcement_upper_limit(memory):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.PROMISE,
        "Warm towel",
    )

    for turn in range(2, 15):
        memory.memory.current_turn = turn
        memory.reinforce_memory(record.memory_id)

    assert record.recall_strength <= 1.0


def test_protected_refusal_memory(memory):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.REFUSAL,
        "Margaret refused the shower",
    )

    assert record.protected is True
    assert record.recall_strength == 1.0
    assert record.priority == MemoryPriority.CRITICAL


def test_protected_memory_reinforcement(memory):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.REFUSAL,
        "Margaret refused the shower",
    )

    memory.memory.current_turn = 2

    memory.reinforce_memory(record.memory_id)

    assert record.recall_strength == 1.0
    assert record.reinforcement_count == 0


def test_conversation_turn_recording(memory, sample_response):
    memory.record_turn(
        student_message="Good morning Margaret.",
        response=sample_response,
    )

    assert memory.memory.current_turn == 1

    history = memory.get_recent_turns()

    assert len(history) == 1
    assert history[0].turn_number == 1
    assert history[0].student_message == "Good morning Margaret."


def test_bounded_conversation_history(memory, sample_response):
    for index in range(20):
        memory.record_turn(
            student_message=f"Test message {index + 1}",
            response=sample_response,
        )

    history = memory.get_recent_turns()

    assert memory.memory.current_turn == 20
    assert len(history) == 12
    assert history[0].turn_number == 9
    assert history[-1].turn_number == 20


# ============================================================
# Recall Engine Tests
# ============================================================


def test_accurate_recall(memory, recall_engine):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.PROMISE,
        "Warm towel after breakfast",
    )

    memory.memory.current_turn = 3

    with patch.object(
        recall_engine.random,
        "random",
        return_value=0.99,
    ):
        result = recall_engine.recall(record.memory_id)

    assert result.recall_state == RecallState.ACCURATE
    assert result.recalled_value == record.value


def test_confused_recall(memory, recall_engine):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.PROMISE,
        "Warm towel after breakfast",
    )

    memory.memory.current_turn = 3

    with (
        patch.object(
            recall_engine.random,
            "random",
            return_value=0.01,
        ),
        patch.object(
            recall_engine,
            "_select_imperfect_state",
            return_value=RecallState.CONFUSED,
        ),
    ):
        result = recall_engine.recall(record.memory_id)

    assert result.recall_state == RecallState.CONFUSED
    assert result.recalled_value != record.value
    assert "tea" in result.recalled_value.lower()
    assert record.value == "Warm towel after breakfast"


def test_factual_memory_preserved(memory, recall_engine):
    memory.memory.current_turn = 1

    original_value = "Warm towel after breakfast"

    record = memory.add_memory(
        MemoryType.PROMISE,
        original_value,
    )

    for turn in range(2, 20):
        memory.memory.current_turn = turn
        recall_engine.recall(record.memory_id)

        assert record.value == original_value


def test_protected_memory_never_forgotten(memory, recall_engine):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.REFUSAL,
        "Margaret declined the shower",
    )

    for turn in range(2, 22):
        memory.memory.current_turn = turn

        result = recall_engine.recall(record.memory_id)

        assert result.recall_state == RecallState.ACCURATE
        assert result.recalled_value == record.value
        assert result.recall_strength == 1.0

    assert record.recall_count == 20


def test_reminder_recovery(memory, recall_engine):
    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.PROMISE,
        "Warm towel after breakfast",
    )

    memory.memory.current_turn = 3

    with (
        patch.object(
            recall_engine.random,
            "random",
            return_value=0.01,
        ),
        patch.object(
            recall_engine,
            "_select_imperfect_state",
            return_value=RecallState.CONFUSED,
        ),
    ):
        initial_recall = recall_engine.recall(record.memory_id)

    assert initial_recall.recall_state == RecallState.CONFUSED

    memory.memory.current_turn = 4

    memory.reinforce_memory(record.memory_id)

    memory.memory.current_turn = 8

    corrected_recall = recall_engine.recall(record.memory_id)

    assert record.recall_strength == pytest.approx(0.85)
    assert record.reinforcement_count == 1
    assert corrected_recall.recall_state == RecallState.ACCURATE
    assert corrected_recall.recalled_value == record.value


# ============================================================
# Recall Context Tests
# ============================================================


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "Do you remember my name?",
            MemoryType.STUDENT_NAME,
        ),
        (
            "What is my name?",
            MemoryType.STUDENT_NAME,
        ),
        (
            "What did I promise you?",
            MemoryType.PROMISE,
        ),
        (
            "When did I say I would bring it?",
            MemoryType.PROMISE,
        ),
        (
            "Good morning Margaret.",
            None,
        ),
        (
            "Would you like a shower?",
            None,
        ),
        (
            "How are you today?",
            None,
        ),
    ],
)
def test_memory_intent_detection(
    recall_builder,
    message,
    expected,
):
    result = recall_builder.detect_memory_type(message)

    assert result == expected


def test_recall_without_existing_memory(
    session,
    recall_builder,
):
    result = recall_builder.generate_recall(
        session,
        "What did I promise you?",
    )

    assert result is None


def test_confused_context_hides_original_fact(
    session,
    recall_builder,
):
    memory = session.memory_manager

    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.PROMISE,
        "Alex will bring a warm towel after breakfast",
    )

    memory.memory.current_turn = 3

    with (
        patch.object(
            session.recall_engine.random,
            "random",
            return_value=0.01,
        ),
        patch.object(
            session.recall_engine,
            "_select_imperfect_state",
            return_value=RecallState.CONFUSED,
        ),
    ):
        recall = recall_builder.generate_recall(
            session,
            "What did I promise you?",
        )

    instructions = recall_builder.build_recall_instructions(recall)

    assert "actual_value" not in instructions
    assert record.value not in str(instructions)
    assert instructions["allow_memory_update"] is False
    assert instructions["recall_state"] == "confused"


def test_reminder_detection(
    session,
    recall_builder,
):
    memory = session.memory_manager

    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.PROMISE,
        "Alex will bring a warm towel after breakfast",
    )

    memory.memory.current_turn = 3

    with (
        patch.object(
            session.recall_engine.random,
            "random",
            return_value=0.01,
        ),
        patch.object(
            session.recall_engine,
            "_select_imperfect_state",
            return_value=RecallState.CONFUSED,
        ),
    ):
        recall_builder.generate_recall(
            session,
            "What did I promise you?",
        )

    memory.memory.current_turn = 4

    reminder = recall_builder.detect_reminder(
        session,
        "No Margaret, I promised you a warm towel.",
    )

    assert reminder is not None
    assert reminder.memory_id == record.memory_id


# ============================================================
# Session Manager Tests
# ============================================================


def test_session_creation(sessions):
    session = sessions.create_session()

    assert session.is_active is True
    assert session.is_paused is False
    assert len(sessions.sessions) == 1


def test_session_isolation(sessions):
    first = sessions.create_session()
    second = sessions.create_session()

    first.memory_manager.memory.current_turn = 1

    first.memory_manager.add_memory(
        MemoryType.STUDENT_NAME,
        "Alex",
    )

    assert first.session_id != second.session_id
    assert len(first.memory_manager.memory.memories) == 1
    assert len(second.memory_manager.memory.memories) == 0


def test_session_retrieval(sessions, session):
    retrieved = sessions.get_session(session.session_id)

    assert retrieved.session_id == session.session_id


def test_session_pause(sessions, session):
    sessions.pause_session(session.session_id)

    assert session.is_paused is True

    with pytest.raises(SessionError):
        sessions.get_session(session.session_id)


def test_session_termination(sessions, session):
    session_id = session.session_id

    sessions.end_session(session_id)

    assert session.is_active is False
    assert len(sessions.sessions) == 0

    with pytest.raises(SessionError):
        sessions.get_session(session_id)


def test_session_memory_cleanup(
    sessions,
    session,
    sample_response,
):
    memory = session.memory_manager

    memory.record_turn(
        "Good morning Margaret.",
        sample_response,
    )

    memory.add_memory(
        MemoryType.STUDENT_NAME,
        "Alex",
    )

    assert len(memory.memory.memories) == 1
    assert len(memory.memory.recent_turns) == 1

    sessions.end_session(session.session_id)

    assert len(memory.memory.memories) == 0
    assert len(memory.memory.recent_turns) == 0
    assert session.is_active is False


def test_close_all_sessions(sessions):
    sessions.create_session()
    sessions.create_session()
    sessions.create_session()

    assert len(sessions.sessions) == 3

    sessions.close_all_sessions()

    assert len(sessions.sessions) == 0


# ============================================================
# Conversation Pipeline Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    ["", "   ", None, 123, "A" * 2001],
)
async def test_invalid_student_message(
    pipeline,
    session,
    persona_engine,
    message,
):
    with pytest.raises(PersonaError):
        await pipeline.process_message(
            session_id=session.session_id,
            student_message=message,
        )

    persona_engine.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_generation_preserves_memory(
    pipeline,
    session,
    persona_engine,
):
    """Ensure failed generation preserves conversation memory."""

    memory = session.memory_manager

    memory.memory.current_turn = 1

    memory.add_memory(
        MemoryType.STUDENT_NAME,
        "Alex",
    )

    original_memory = memory.memory.model_dump(
        mode="json",
        exclude={"last_activity"},
    )

    persona_engine.generate.side_effect = PersonaError("Simulated Gemini failure")

    with pytest.raises(PersonaError):
        await pipeline.process_message(
            session_id=session.session_id,
            student_message="Good morning Margaret.",
        )

    current_memory = memory.memory.model_dump(
        mode="json",
        exclude={"last_activity"},
    )

    assert current_memory == original_memory
    assert memory.memory.current_turn == 1
    assert len(memory.memory.memories) == 1
    assert memory.memory.memories[0].value == "Alex"
    assert len(memory.memory.recent_turns) == 0

    persona_engine.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_recall_preserves_state(
    pipeline,
    session,
    persona_engine,
):
    """Ensure failed recall preserves memory and random state."""

    memory = session.memory_manager

    memory.memory.current_turn = 1

    record = memory.add_memory(
        MemoryType.PROMISE,
        "Warm towel after breakfast",
    )

    memory.memory.current_turn = 3

    original_memory = memory.memory.model_dump(
        mode="json",
        exclude={"last_activity"},
    )

    original_random_state = session.recall_engine.random.getstate()

    original_recall_count = record.recall_count

    original_recall_strength = record.recall_strength

    persona_engine.generate.side_effect = PersonaError("Simulated API timeout")

    with pytest.raises(PersonaError):
        await pipeline.process_message(
            session_id=session.session_id,
            student_message="What did I promise you?",
        )

    current_memory = memory.memory.model_dump(
        mode="json",
        exclude={"last_activity"},
    )

    assert current_memory == original_memory

    assert session.recall_engine.random.getstate() == original_random_state

    assert memory.memory.current_turn == 3
    assert len(memory.memory.memories) == 1
    assert len(memory.memory.recent_turns) == 0

    current_record = memory.get_memory_by_id(record.memory_id)

    assert current_record is not None

    assert current_record.recall_count == original_recall_count

    assert current_record.recall_strength == pytest.approx(original_recall_strength)

    assert current_record.value == "Warm towel after breakfast"

    persona_engine.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_paused_session_rejects_messages(
    pipeline,
    sessions,
    session,
    persona_engine,
):
    """Ensure paused sessions reject student messages."""

    sessions.pause_session(session.session_id)

    with pytest.raises(SessionError):
        await pipeline.process_message(
            session_id=session.session_id,
            student_message="Good morning Margaret.",
        )

    persona_engine.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_terminated_session_rejects_messages(
    pipeline,
    sessions,
    session,
    persona_engine,
):
    """Ensure terminated sessions reject student messages."""

    session_id = session.session_id

    sessions.end_session(session_id)

    with pytest.raises(SessionError):
        await pipeline.process_message(
            session_id=session_id,
            student_message="Good morning Margaret.",
        )

    persona_engine.generate.assert_not_awaited()
