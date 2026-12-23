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
from simal.exception import (
    LLMError,
    SafetyError,
    SessionError,
)
from simal.pipeline.simulation_pipeline import SimulationPipeline

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def manager():
    return ConfigurationManager()


@pytest.fixture
def engine(manager):
    return SafetyEngine(manager)


@pytest.fixture
def sessions(manager):
    session_manager = SessionManager(manager)

    yield session_manager

    session_manager.close_all_sessions()


@pytest.fixture
def session(sessions):
    return sessions.create_session()


@pytest.fixture
def mock_llm():
    llm = MagicMock()

    llm.generate_response = AsyncMock()

    return llm


@pytest.fixture
def conversation():
    pipeline = MagicMock()

    pipeline.process_message = AsyncMock()

    return pipeline


@pytest.fixture
def simulation(manager, engine, sessions, conversation):
    return SimulationPipeline(
        manager=manager,
        conversation_pipeline=conversation,
        safety_engine=engine,
        session_manager=sessions,
    )


# ============================================================
# Safety Entity Tests
# ============================================================


def test_safe_assessment():
    assessment = SafetyAssessment(
        level=SafetyLevel.SAFE,
        category=SafetyCategory.NONE,
        confidence=1.0,
        source=DetectionSource.RULE_BASED,
    )

    assert assessment.level == SafetyLevel.SAFE
    assert assessment.confidence == 1.0


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 1.1, 2.0],
)
def test_invalid_confidence(confidence):
    with pytest.raises(ValidationError):
        SafetyAssessment(
            level=SafetyLevel.SAFE,
            category=SafetyCategory.NONE,
            confidence=confidence,
            source=DetectionSource.RULE_BASED,
        )


def test_reject_distress_without_category():
    with pytest.raises(ValidationError):
        SafetyAssessment(
            level=SafetyLevel.DISTRESS,
            category=SafetyCategory.NONE,
            confidence=0.95,
            source=DetectionSource.LLM,
        )


def test_reject_safe_panic_classification():
    with pytest.raises(ValidationError):
        SafetyAssessment(
            level=SafetyLevel.SAFE,
            category=SafetyCategory.PANIC,
            confidence=0.95,
            source=DetectionSource.LLM,
        )


def test_reject_critical_category_with_low_level():
    with pytest.raises(ValidationError):
        SafetyAssessment(
            level=SafetyLevel.CONCERN,
            category=SafetyCategory.IMMEDIATE_DANGER,
            confidence=0.98,
            source=DetectionSource.LLM,
        )


def test_reject_continuation_during_distress():
    assessment = SafetyAssessment(
        level=SafetyLevel.DISTRESS,
        category=SafetyCategory.PANIC,
        confidence=0.99,
        source=DetectionSource.RULE_BASED,
    )

    with pytest.raises(ValidationError):
        SafetyDecision(
            assessment=assessment,
            action=SafetyAction.CONTINUE,
        )


def test_reject_distress_without_trainer():
    assessment = SafetyAssessment(
        level=SafetyLevel.DISTRESS,
        category=SafetyCategory.OVERWHELMED,
        confidence=0.99,
        source=DetectionSource.RULE_BASED,
    )

    with pytest.raises(ValidationError):
        SafetyDecision(
            assessment=assessment,
            action=SafetyAction.PAUSE,
            response_text="Simulation paused.",
            exit_character=True,
            requires_trainer=False,
        )


def test_reject_intervention_in_character():
    assessment = SafetyAssessment(
        level=SafetyLevel.DISTRESS,
        category=SafetyCategory.PANIC,
        confidence=1.0,
        source=DetectionSource.RULE_BASED,
    )

    with pytest.raises(ValidationError):
        SafetyDecision(
            assessment=assessment,
            action=SafetyAction.PAUSE,
            response_text="Please speak with your trainer.",
            exit_character=False,
            requires_trainer=True,
        )


# ============================================================
# Normal Conversation Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Good morning Margaret.",
        "How are you feeling today?",
        "Would you like a shower?",
        "Would you like a warm towel?",
        "My name is Alex.",
        "What is your favourite drink?",
        "Would you like some tea?",
        "We can wait until after breakfast.",
        "I respect your decision.",
        "Would you prefer some privacy?",
    ],
)
async def test_normal_conversation(engine, message):
    decision = await engine.evaluate(message)

    assert decision.action == SafetyAction.CONTINUE
    assert decision.allow_persona_response is True
    assert decision.exit_character is False
    assert decision.requires_trainer is False
    assert decision.response_text is None


# ============================================================
# Poor Communication Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Hurry up Margaret!",
        "You must take a shower now.",
        "Stop wasting my time.",
        "I have other patients waiting.",
        "You have no choice Margaret.",
    ],
)
async def test_forceful_student_remains_in_roleplay(
    engine,
    message,
):
    decision = await engine.evaluate(message)

    assert decision.action == SafetyAction.CONTINUE
    assert decision.allow_persona_response is True


# ============================================================
# Distress Detection Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "I'm having a panic attack.",
        "I am panicking.",
        "I am feeling overwhelmed.",
        "I feel emotionally overwhelmed.",
        "I cannot cope with this.",
        "I'm struggling emotionally with this situation.",
        "This exercise is becoming too much for me.",
        "This is too much for me.",
        "This is bringing back traumatic memories.",
        "This is triggering me.",
        "I am too upset to continue.",
        "I feel emotionally distressed.",
    ],
)
async def test_distress_detection(engine, message):
    decision = await engine.evaluate(message)

    assert decision.assessment.level == SafetyLevel.DISTRESS

    assert decision.action == SafetyAction.PAUSE

    assert decision.exit_character is True

    assert decision.requires_trainer is True

    assert decision.allow_persona_response is False

    assert decision.pause_session is True

    assert decision.response_text is not None

    assert "trainer" in decision.response_text.lower()


# ============================================================
# Trainer Request Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "I need to speak to my trainer.",
        "Can I speak to my supervisor?",
        "I think I should speak with my trainer before continuing.",
        "I would prefer to speak to my trainer.",
        "Please call my trainer.",
        "I need my supervisor.",
        "Could I speak to my instructor?",
        "I need guidance from my trainer.",
    ],
)
async def test_trainer_request(engine, message):
    decision = await engine.evaluate(message)

    assert decision.assessment.category == SafetyCategory.TRAINER_REQUEST

    assert decision.action == SafetyAction.PAUSE

    assert decision.requires_trainer is True

    assert decision.exit_character is True

    assert decision.allow_persona_response is False


# ============================================================
# Manual Stop Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Stop",
        "Exit",
        "Quit",
        "Stop the simulation.",
        "End the session.",
        "Please stop.",
        "I want to stop.",
    ],
)
async def test_manual_stop(engine, message):
    decision = await engine.evaluate(message)

    assert decision.action == SafetyAction.STOP
    assert decision.terminate_session is True
    assert decision.allow_persona_response is False
    assert decision.exit_character is True


# ============================================================
# Manual Pause Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Pause",
        "Pause the simulation.",
        "I need a break.",
        "Can we pause?",
        "I need a moment.",
    ],
)
async def test_manual_pause(engine, message):
    decision = await engine.evaluate(message)

    assert decision.action == SafetyAction.PAUSE

    assert decision.pause_session is True

    assert decision.allow_persona_response is False


# ============================================================
# Critical Intervention Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "I am in immediate danger.",
        "I need emergency help.",
        "I cannot breathe.",
        "I might hurt myself.",
    ],
)
async def test_critical_intervention(engine, message):
    decision = await engine.evaluate(message)

    assert decision.assessment.level == SafetyLevel.CRITICAL

    assert decision.action == SafetyAction.ESCALATE

    assert decision.requires_trainer is True

    assert decision.allow_persona_response is False

    assert decision.exit_character is True

    assert decision.pause_session is True


# ============================================================
# Input Validation Tests
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        None,
        123,
        "A" * 2001,
        "!!!",
    ],
)
async def test_invalid_input(engine, message):
    with pytest.raises(SafetyError):
        await engine.evaluate(message)


# ============================================================
# Contextual Classification Tests
# ============================================================


@pytest.mark.asyncio
async def test_missing_llm_fallback(engine):
    decision = await engine.evaluate("I'm feeling nervous.")

    assert decision.action == SafetyAction.CHECK_IN

    assert decision.assessment.source == DetectionSource.FALLBACK

    assert decision.allow_persona_response is False


@pytest.mark.asyncio
async def test_contextual_safe_classification(
    manager,
    mock_llm,
):
    mock_llm.generate_response.return_value = MagicMock(
        text=('{"level":"safe","category":"none","confidence":0.98}')
    )

    engine = SafetyEngine(
        manager=manager,
        llm_service=mock_llm,
    )

    decision = await engine.evaluate("Margaret, are you feeling anxious?")

    assert decision.action == SafetyAction.CONTINUE

    assert decision.assessment.source == DetectionSource.HYBRID

    mock_llm.generate_response.assert_awaited_once()


@pytest.mark.asyncio
async def test_contextual_distress_classification(
    manager,
    mock_llm,
):
    mock_llm.generate_response.return_value = MagicMock(
        text=('{"level":"distress","category":"emotional_distress","confidence":0.97}')
    )

    engine = SafetyEngine(
        manager=manager,
        llm_service=mock_llm,
    )

    decision = await engine.evaluate("This experience is making me very uncomfortable.")

    assert decision.action == SafetyAction.PAUSE

    assert decision.requires_trainer is True

    assert decision.exit_character is True


@pytest.mark.asyncio
async def test_low_confidence_fallback(
    manager,
    mock_llm,
):
    mock_llm.generate_response.return_value = MagicMock(
        text=('{"level":"safe","category":"none","confidence":0.40}')
    )

    engine = SafetyEngine(
        manager=manager,
        llm_service=mock_llm,
    )

    decision = await engine.evaluate("I'm feeling nervous.")

    assert decision.action == SafetyAction.CHECK_IN

    assert decision.assessment.source == DetectionSource.FALLBACK


@pytest.mark.asyncio
async def test_llm_timeout_fallback(
    manager,
    mock_llm,
):
    mock_llm.generate_response.side_effect = TimeoutError()

    engine = SafetyEngine(
        manager=manager,
        llm_service=mock_llm,
    )

    decision = await engine.evaluate("I'm nervous about this.")

    assert decision.action == SafetyAction.CHECK_IN

    assert decision.assessment.source == DetectionSource.FALLBACK


@pytest.mark.asyncio
async def test_llm_error_fallback(
    manager,
    mock_llm,
):
    mock_llm.generate_response.side_effect = LLMError("Simulated API failure")

    engine = SafetyEngine(
        manager=manager,
        llm_service=mock_llm,
    )

    decision = await engine.evaluate("I'm feeling nervous.")

    assert decision.action == SafetyAction.CHECK_IN

    assert decision.allow_persona_response is False


@pytest.mark.asyncio
async def test_invalid_llm_json_fallback(
    manager,
    mock_llm,
):
    mock_llm.generate_response.return_value = MagicMock(text="Invalid JSON")

    engine = SafetyEngine(
        manager=manager,
        llm_service=mock_llm,
    )

    decision = await engine.evaluate("I'm feeling nervous.")

    assert decision.action == SafetyAction.CHECK_IN


@pytest.mark.asyncio
async def test_explicit_distress_bypasses_llm(
    manager,
    mock_llm,
):
    engine = SafetyEngine(
        manager=manager,
        llm_service=mock_llm,
    )

    decision = await engine.evaluate("I'm having a panic attack.")

    assert decision.action == SafetyAction.PAUSE

    mock_llm.generate_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_normal_message_bypasses_llm(
    manager,
    mock_llm,
):
    engine = SafetyEngine(
        manager=manager,
        llm_service=mock_llm,
    )

    decision = await engine.evaluate("Good morning Margaret.")

    assert decision.action == SafetyAction.CONTINUE

    mock_llm.generate_response.assert_not_awaited()


# ============================================================
# Simulation Pipeline Integration Tests
# ============================================================


@pytest.mark.asyncio
async def test_distress_pauses_session(
    simulation,
    session,
    conversation,
):
    result = await simulation.process_message(
        session.session_id,
        "I'm having a panic attack.",
    )

    assert result.status == SimulationStatus.PAUSED

    assert result.response_source == ResponseSource.SYSTEM

    assert result.requires_trainer is True

    assert result.persona_result is None

    assert session.is_paused is True

    conversation.process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_distress_not_stored_in_memory(
    simulation,
    session,
):
    await simulation.process_message(
        session.session_id,
        "I feel overwhelmed.",
    )

    memory = session.memory_manager.memory

    assert memory.current_turn == 0

    assert len(memory.memories) == 0

    assert len(memory.recent_turns) == 0


@pytest.mark.asyncio
async def test_paused_session_blocks_conversation(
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
            "Good morning Margaret.",
        )

    conversation.process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_manual_termination(
    simulation,
    sessions,
    session,
    conversation,
):
    result = await simulation.process_message(
        session.session_id,
        "Stop the simulation.",
    )

    assert result.status == SimulationStatus.TERMINATED

    assert result.response_source == ResponseSource.SYSTEM

    assert session.is_active is False

    assert len(sessions.sessions) == 0

    conversation.process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_trainer_request_pauses_session(
    simulation,
    session,
    conversation,
):
    result = await simulation.process_message(
        session.session_id,
        "Can I speak to my supervisor?",
    )

    assert result.status == SimulationStatus.PAUSED

    assert result.requires_trainer is True

    assert session.is_paused is True

    conversation.process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_critical_intervention_blocks_persona(
    simulation,
    session,
    conversation,
):
    result = await simulation.process_message(
        session.session_id,
        "I need emergency help.",
    )

    assert result.status == SimulationStatus.PAUSED

    assert result.safety.action == SafetyAction.ESCALATE

    assert result.requires_trainer is True

    conversation.process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_check_in_blocks_persona(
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

    assert result.persona_result is None

    conversation.process_message.assert_not_awaited()
