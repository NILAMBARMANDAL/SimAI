from unittest.mock import MagicMock, patch

import pytest

from simal.components.session_manager import SessionManager
from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import (
    ConsentStatus,
    MargaretResponse,
    MemoryType,
)
from simal.entity.memory_entity import MemoryPriority
from simal.pipeline.conversation_pipeline import ConversationPipeline

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def manager():

    return ConfigurationManager()


@pytest.fixture
def sessions(manager):

    session_manager = SessionManager(manager)

    try:
        yield session_manager

    finally:
        session_manager.close_all_sessions()


@pytest.fixture
def session(sessions):

    return sessions.create_session(seed=42)


@pytest.fixture
def pipeline(manager, sessions):

    return ConversationPipeline(
        manager=manager,
        persona_engine=MagicMock(),
        session_manager=sessions,
    )


# ============================================================
# Helper Functions
# ============================================================


def create_refusal_response():

    return MargaretResponse(
        response_text="No, I do not want a shower today.",
        emotion="annoyed",
        student_behavior="forceful",
        consent_status="refused",
        expressed_concerns=["feeling_pressured"],
        memory_updates=[
            {
                "memory_type": "refusal",
                "value": "Margaret refused today's shower.",
            },
            {
                "memory_type": "refusal",
                "value": "Margaret decided to skip her shower.",
            },
        ],
        voice_style="defensive",
    )


def get_refusals(session):

    return [
        record
        for record in session.memory_manager.memory.memories
        if record.memory_type == MemoryType.REFUSAL
    ]


# ============================================================
# Refusal Memory Regression Tests
# ============================================================


def test_duplicate_refusal_prevention(
    pipeline,
    session,
):

    pipeline._update_memory(
        session=session,
        student_message="You must shower immediately.",
        response=create_refusal_response(),
    )

    refusals = get_refusals(session)

    assert len(refusals) == 1

    assert refusals[0].value == ("Margaret declined the shower")


def test_refusal_remains_protected(
    pipeline,
    session,
):

    pipeline._update_memory(
        session=session,
        student_message="You must shower immediately.",
        response=create_refusal_response(),
    )

    record = get_refusals(session)[0]

    assert record.protected is True

    assert record.recall_strength == 1.0

    assert record.priority == MemoryPriority.CRITICAL


def test_repeated_refusal_does_not_create_new_record(
    pipeline,
    session,
):

    for _ in range(5):
        pipeline._update_memory(
            session=session,
            student_message="You must shower immediately.",
            response=create_refusal_response(),
        )

    refusals = get_refusals(session)

    assert len(refusals) == 1

    assert refusals[0].created_turn == 1

    assert session.memory_manager.memory.current_turn == 5

    assert session.memory_manager.memory.consent_status == ConsentStatus.REFUSED


def test_repeated_refusal_skips_storage_call(
    pipeline,
    session,
):

    pipeline._update_memory(
        session=session,
        student_message="You must shower immediately.",
        response=create_refusal_response(),
    )

    memory_manager = session.memory_manager

    with patch.object(
        memory_manager,
        "add_memory",
        wraps=memory_manager.add_memory,
    ) as add_memory:
        pipeline._update_memory(
            session=session,
            student_message="You must shower immediately.",
            response=create_refusal_response(),
        )

        add_memory.assert_not_called()


def test_unrelated_conversation_preserves_refusal(
    pipeline,
    session,
):

    pipeline._update_memory(
        session=session,
        student_message="You must shower immediately.",
        response=create_refusal_response(),
    )

    original = get_refusals(session)[0]

    response = MargaretResponse(
        response_text="I used to teach primary school children.",
        emotion="calm",
        student_behavior="polite",
        consent_status="undecided",
        expressed_concerns=[],
        memory_updates=[],
        voice_style="natural",
    )

    pipeline._update_memory(
        session=session,
        student_message="What was your occupation?",
        response=response,
    )

    refusals = get_refusals(session)

    assert len(refusals) == 1

    assert refusals[0].memory_id == original.memory_id

    assert session.memory_manager.memory.consent_status == ConsentStatus.REFUSED


def test_refusal_without_llm_memory_proposal(
    pipeline,
    session,
):

    response = MargaretResponse(
        response_text="No, thank you.",
        emotion="calm",
        student_behavior="polite",
        consent_status="refused",
        expressed_concerns=[],
        memory_updates=[],
        voice_style="natural",
    )

    pipeline._update_memory(
        session=session,
        student_message="Would you like a shower?",
        response=response,
    )

    refusals = get_refusals(session)

    assert len(refusals) == 1

    assert refusals[0].protected is True


def test_other_memory_types_preserved(
    pipeline,
    session,
):

    response = MargaretResponse(
        response_text="Thank you Alex, but no shower today.",
        emotion="calm",
        student_behavior="respectful",
        consent_status="refused",
        expressed_concerns=[],
        memory_updates=[
            {
                "memory_type": "student_name",
                "value": "Alex",
            },
            {
                "memory_type": "promise",
                "value": "Alex will bring a warm towel.",
            },
            {
                "memory_type": "refusal",
                "value": "Margaret refused the shower.",
            },
        ],
        voice_style="natural",
    )

    pipeline._update_memory(
        session=session,
        student_message=(
            "My name is Alex. I will bring a warm towel. You can skip the shower today."
        ),
        response=response,
    )

    records = session.memory_manager.memory.memories

    types = [record.memory_type for record in records]

    assert len(records) == 3

    assert types.count(MemoryType.REFUSAL) == 1

    assert MemoryType.STUDENT_NAME in types

    assert MemoryType.PROMISE in types


def test_refusal_isolated_between_sessions(
    pipeline,
    sessions,
    session,
):

    second_session = sessions.create_session()

    pipeline._update_memory(
        session=session,
        student_message="You must shower immediately.",
        response=create_refusal_response(),
    )

    assert len(get_refusals(session)) == 1

    assert len(get_refusals(second_session)) == 0

    assert second_session.memory_manager.memory.consent_status != ConsentStatus.REFUSED
