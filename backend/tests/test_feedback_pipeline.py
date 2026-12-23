from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from simal.components.feedback_engine import FeedbackEngine
from simal.components.session_manager import SessionManager
from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import MargaretResponse
from simal.entity.feedback_entity import (
    CompletionReason,
    FeedbackSource,
)
from simal.exception import FeedbackError, SessionError
from simal.pipeline.feedback_pipeline import FeedbackPipeline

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
def engine(manager):
    return FeedbackEngine(manager)


@pytest.fixture
def pipeline(manager, sessions, engine):
    return FeedbackPipeline(
        manager=manager,
        session_manager=sessions,
        feedback_engine=engine,
    )


@pytest.fixture
def session(sessions):
    return sessions.create_session()


@pytest.fixture
def populated_session(session):
    response = MargaretResponse(
        response_text="Good morning Alex.",
        emotion="calm",
        student_behavior="polite",
        consent_status="undecided",
        expressed_concerns=[],
        memory_updates=[],
        voice_style="natural",
    )

    session.memory_manager.record_turn(
        student_message="Good morning Margaret. My name is Alex.",
        response=response,
    )

    return session


# ============================================================
# Initialization
# ============================================================


def test_feedback_pipeline_initialization(
    pipeline,
    sessions,
    engine,
):
    assert pipeline.session_manager is sessions
    assert pipeline.feedback_engine is engine


# ============================================================
# Session Completion
# ============================================================


@pytest.mark.asyncio
async def test_successful_session_completion(
    pipeline,
    populated_session,
):
    result = await pipeline.complete_session(populated_session.session_id)

    assert result.total_turns == 1
    assert result.evaluated_turns == 1
    assert result.source == FeedbackSource.RULE_BASED
    assert len(result.report.assessments) == 5


@pytest.mark.asyncio
async def test_session_removed_after_completion(
    pipeline,
    populated_session,
    sessions,
):
    session_id = populated_session.session_id

    await pipeline.complete_session(session_id)

    assert session_id not in sessions.sessions
    assert populated_session.is_active is False


@pytest.mark.asyncio
async def test_original_memory_cleared(
    pipeline,
    populated_session,
):
    memory = populated_session.memory_manager.memory

    assert len(memory.recent_turns) == 1

    await pipeline.complete_session(populated_session.session_id)

    assert len(memory.recent_turns) == 0
    assert len(memory.memories) == 0


@pytest.mark.asyncio
async def test_feedback_preserves_original_evidence(
    pipeline,
    populated_session,
):
    result = await pipeline.complete_session(populated_session.session_id)

    assert len(result.evidence) > 0

    assert result.evidence[0].turn_number == 1

    assert (
        result.evidence[0].student_message == "Good morning Margaret. My name is Alex."
    )


@pytest.mark.asyncio
async def test_empty_session_completion(
    pipeline,
    session,
):
    result = await pipeline.complete_session(session.session_id)

    assert result.total_turns == 0
    assert result.evaluated_turns == 0
    assert result.report.observed_categories == 0


@pytest.mark.asyncio
async def test_duplicate_session_completion(
    pipeline,
    populated_session,
):
    session_id = populated_session.session_id

    await pipeline.complete_session(session_id)

    with pytest.raises(SessionError):
        await pipeline.complete_session(session_id)


@pytest.mark.asyncio
async def test_unknown_session_rejected(
    pipeline,
):
    with pytest.raises(SessionError):
        await pipeline.complete_session(uuid4())


# ============================================================
# Completion Reasons
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [
        CompletionReason.COMPLETED,
        CompletionReason.STUDENT_ENDED,
        CompletionReason.DISTRESS,
        CompletionReason.TRAINER_REQUEST,
        CompletionReason.TIMEOUT,
    ],
)
async def test_completion_reason_preserved(
    pipeline,
    populated_session,
    reason,
):
    result = await pipeline.complete_session(
        session_id=populated_session.session_id,
        completion_reason=reason,
    )

    assert result.completion_reason == reason


@pytest.mark.asyncio
async def test_paused_session_completion(
    pipeline,
    sessions,
    populated_session,
):
    session_id = populated_session.session_id

    sessions.pause_session(session_id)

    result = await pipeline.complete_session(
        session_id=session_id,
        completion_reason=CompletionReason.DISTRESS,
    )

    assert result.completion_reason == CompletionReason.DISTRESS

    assert session_id not in sessions.sessions


# ============================================================
# Session Isolation
# ============================================================


@pytest.mark.asyncio
async def test_other_sessions_remain_active(
    pipeline,
    sessions,
    populated_session,
):
    second_session = sessions.create_session()

    await pipeline.complete_session(populated_session.session_id)

    assert second_session.is_active is True

    assert second_session.session_id in sessions.sessions

    assert len(sessions.sessions) == 1


# ============================================================
# Failure Recovery
# ============================================================


@pytest.mark.asyncio
async def test_cleanup_when_feedback_generation_fails(
    pipeline,
    sessions,
    engine,
    populated_session,
):
    session_id = populated_session.session_id

    engine.generate = AsyncMock(side_effect=FeedbackError("Simulated feedback failure"))

    with pytest.raises(FeedbackError):
        await pipeline.complete_session(session_id)

    assert session_id not in sessions.sessions

    assert populated_session.is_active is False

    assert len(populated_session.memory_manager.memory.recent_turns) == 0

    engine.generate.assert_awaited_once()

    snapshot = engine.generate.await_args.kwargs["memory"]

    assert len(snapshot.recent_turns) == 0
    assert len(snapshot.memories) == 0
