from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from simal.components.safety_engine import SafetyEngine
from simal.components.session_manager import SessionManager
from simal.config.configuration import ConfigurationManager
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
    SimulationStatus,
)
from simal.exception import SessionError
from simal.pipeline.simulation_pipeline import SimulationPipeline

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def manager():
    return ConfigurationManager()


@pytest.fixture
def sessions(manager):
    session_manager = SessionManager(manager)

    yield session_manager

    session_manager.close_all_sessions()


@pytest.fixture
def session(sessions):
    return sessions.create_session()


@pytest.fixture
def conversation():
    pipeline = MagicMock()

    pipeline.process_message = AsyncMock()

    return pipeline


@pytest.fixture
def simulation(manager, sessions, conversation):
    safety = SafetyEngine(manager)

    return SimulationPipeline(
        manager=manager,
        conversation_pipeline=conversation,
        safety_engine=safety,
        session_manager=sessions,
    )


# ============================================================
# Session Initialization
# ============================================================


def test_initial_check_in_state(session):
    assert session.pending_check_in is False
    assert session.is_active is True
    assert session.is_paused is False


def test_independent_session_locks(session):
    assert session.lock is not session.simulation_lock

    assert session.lock.locked() is False

    assert session.simulation_lock.locked() is False


def test_session_lock_isolation(sessions):
    first = sessions.create_session()
    second = sessions.create_session()

    assert first.simulation_lock is not second.simulation_lock
    assert first.lock is not second.lock


# ============================================================
# Check-in Activation
# ============================================================


@pytest.mark.asyncio
async def test_check_in_activation(
    simulation,
    session,
    conversation,
):
    result = await simulation.process_message(
        session.session_id,
        "I'm feeling nervous.",
    )

    assert result.status == SimulationStatus.CHECK_IN

    assert result.response_source == ResponseSource.SYSTEM

    assert result.requires_confirmation is True

    assert result.can_continue is False

    assert session.pending_check_in is True

    assert result.persona_result is None

    conversation.process_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Good morning Margaret.",
        "Would you like a shower?",
        "My name is Alex.",
        "Would you like some tea?",
        "Tell me about your garden.",
    ],
)
async def test_unrelated_messages_cannot_bypass_check_in(
    simulation,
    session,
    conversation,
    message,
):
    await simulation.process_message(
        session.session_id,
        "I'm feeling nervous.",
    )

    result = await simulation.process_message(
        session.session_id,
        message,
    )

    assert result.status == SimulationStatus.CHECK_IN

    assert session.pending_check_in is True

    assert result.is_margaret_response is False

    conversation.process_message.assert_not_awaited()


# ============================================================
# Explicit Continuation
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Continue",
        "Please continue.",
        "Yes, I can continue.",
        "I'm okay. Let's continue.",
        "I am ready to continue.",
        "Let's continue.",
        "Resume the simulation.",
        "I'm comfortable continuing.",
    ],
)
async def test_explicit_continuation(
    simulation,
    session,
    conversation,
    message,
):
    await simulation.process_message(
        session.session_id,
        "I'm feeling nervous.",
    )

    result = await simulation.process_message(
        session.session_id,
        message,
    )

    assert result.status == SimulationStatus.ACTIVE

    assert result.safety.action == SafetyAction.RESUME

    assert result.response_source == ResponseSource.SYSTEM

    assert result.is_resumed is True

    assert result.can_continue is True

    assert session.pending_check_in is False

    assert session.is_paused is False

    assert session.is_active is True

    conversation.process_message.assert_not_awaited()


# ============================================================
# Declining Continuation
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "No",
        "No thanks.",
        "Not yet.",
        "I'm not ready.",
        "I need more time.",
        "I want to pause.",
    ],
)
async def test_declined_continuation(
    simulation,
    session,
    conversation,
    message,
):
    await simulation.process_message(
        session.session_id,
        "I'm feeling nervous.",
    )

    result = await simulation.process_message(
        session.session_id,
        message,
    )

    assert result.status == SimulationStatus.PAUSED

    assert session.is_paused is True

    assert session.pending_check_in is False

    assert result.can_continue is False

    conversation.process_message.assert_not_awaited()


# ============================================================
# Distress During Check-in
# ============================================================


@pytest.mark.asyncio
async def test_distress_during_check_in(
    simulation,
    session,
    conversation,
):
    await simulation.process_message(
        session.session_id,
        "I'm feeling nervous.",
    )

    result = await simulation.process_message(
        session.session_id,
        "I'm having a panic attack.",
    )

    assert result.status == SimulationStatus.PAUSED

    assert result.requires_trainer is True

    assert session.pending_check_in is False

    assert session.is_paused is True

    conversation.process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_trainer_request_during_check_in(
    simulation,
    session,
    conversation,
):
    await simulation.process_message(
        session.session_id,
        "I'm feeling nervous.",
    )

    result = await simulation.process_message(
        session.session_id,
        "Can I speak to my trainer?",
    )

    assert result.status == SimulationStatus.PAUSED

    assert result.requires_trainer is True

    assert session.pending_check_in is False

    conversation.process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_critical_distress_during_check_in(
    simulation,
    session,
    conversation,
):
    await simulation.process_message(
        session.session_id,
        "I'm feeling nervous.",
    )

    result = await simulation.process_message(
        session.session_id,
        "I need emergency help.",
    )

    assert result.status == SimulationStatus.PAUSED

    assert result.safety.action == SafetyAction.ESCALATE

    assert result.requires_trainer is True

    assert session.pending_check_in is False

    conversation.process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_manual_stop_during_check_in(
    simulation,
    session,
    sessions,
    conversation,
):
    await simulation.process_message(
        session.session_id,
        "I'm feeling nervous.",
    )

    result = await simulation.process_message(
        session.session_id,
        "Stop the simulation.",
    )

    assert result.status == SimulationStatus.TERMINATED

    assert session.is_active is False

    assert session.pending_check_in is False

    assert len(sessions.sessions) == 0

    conversation.process_message.assert_not_awaited()


# ============================================================
# Memory Integrity
# ============================================================


@pytest.mark.asyncio
async def test_check_in_preserves_conversation_memory(
    simulation,
    session,
    conversation,
):
    messages = [
        "I'm feeling nervous.",
        "Good morning Margaret.",
        "Would you like a shower?",
        "I'm okay. Let's continue.",
    ]

    for message in messages:
        await simulation.process_message(
            session.session_id,
            message,
        )

    memory = session.memory_manager.memory

    assert memory.current_turn == 0

    assert len(memory.recent_turns) == 0

    assert len(memory.memories) == 0

    assert session.pending_check_in is False

    conversation.process_message.assert_not_awaited()


# ============================================================
# Session Isolation
# ============================================================


@pytest.mark.asyncio
async def test_check_in_session_isolation(
    simulation,
    sessions,
):
    first = sessions.create_session()

    second = sessions.create_session()

    await simulation.process_message(
        first.session_id,
        "I'm feeling nervous.",
    )

    assert first.pending_check_in is True

    assert second.pending_check_in is False

    assert second.is_active is True

    assert second.is_paused is False


# ============================================================
# Resume Validation
# ============================================================


@pytest.mark.parametrize(
    "source",
    [
        DetectionSource.LLM,
        DetectionSource.HYBRID,
        DetectionSource.RULE_BASED,
        DetectionSource.FALLBACK,
    ],
)
def test_reject_automatic_resume(source):
    assessment = SafetyAssessment(
        level=SafetyLevel.SAFE,
        category=SafetyCategory.NONE,
        confidence=1.0,
        source=source,
    )

    with pytest.raises(ValidationError):
        SafetyDecision(
            assessment=assessment,
            action=SafetyAction.RESUME,
            response_text="Simulation resumed.",
            exit_character=True,
            requires_trainer=False,
        )


def test_valid_manual_resume():
    assessment = SafetyAssessment(
        level=SafetyLevel.SAFE,
        category=SafetyCategory.NONE,
        confidence=1.0,
        source=DetectionSource.MANUAL,
    )

    decision = SafetyDecision(
        assessment=assessment,
        action=SafetyAction.RESUME,
        response_text="Simulation resumed.",
        exit_character=True,
        requires_trainer=False,
    )

    assert decision.resume_session is True

    assert decision.allow_persona_response is False

    assert decision.pause_session is False

    assert decision.requires_confirmation is False


@pytest.mark.asyncio
async def test_distress_pause_cannot_be_bypassed(
    simulation,
    session,
    conversation,
):
    await simulation.process_message(
        session.session_id,
        "I'm having a panic attack.",
    )

    with pytest.raises(SessionError):
        await simulation.process_message(
            session.session_id,
            "I'm okay. Let's continue.",
        )

    assert session.is_paused is True

    conversation.process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_repeated_check_in(
    simulation,
    session,
    conversation,
):
    for _ in range(3):
        result = await simulation.process_message(
            session.session_id,
            "I'm feeling nervous.",
        )

        assert result.status == SimulationStatus.CHECK_IN

        assert session.pending_check_in is True

    conversation.process_message.assert_not_awaited()
