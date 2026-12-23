from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from simal.components.feedback_engine import FeedbackEngine
from simal.components.memory_manager import MemoryManager
from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import MargaretResponse
from simal.entity.feedback_entity import (
    CategoryAssessment,
    CompletionReason,
    ConversationEvidence,
    FeedbackCategory,
    FeedbackReport,
    FeedbackResult,
    FeedbackSource,
    PerformanceRating,
    SuggestedResponse,
)
from simal.entity.llm_entity import TokenUsage
from simal.entity.memory_entity import ConversationMemory
from simal.exception import FeedbackError, LLMError
from simal.prompts.feedback_prompt import build_feedback_prompt

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def manager():
    return ConfigurationManager()


@pytest.fixture
def engine(manager):
    return FeedbackEngine(manager)


@pytest.fixture
def memory(manager):
    return MemoryManager(manager)


@pytest.fixture
def mock_llm():
    service = MagicMock()

    service.generate_response = AsyncMock()

    return service


@pytest.fixture
def llm_engine(manager, mock_llm):
    return FeedbackEngine(
        manager=manager,
        llm_service=mock_llm,
    )


@pytest.fixture
def sample_report():
    return FeedbackReport(
        summary=(
            "You introduced yourself clearly and "
            "subsequently respected Margaret's refusal."
        ),
        assessments=[
            CategoryAssessment(
                category="communication",
                rating="good",
                observation="You introduced yourself clearly.",
                evidence_turns=[1],
            ),
            CategoryAssessment(
                category="consent",
                rating="developing",
                observation=(
                    "You initially pressured Margaret but later respected her decision."
                ),
                evidence_turns=[2, 3],
            ),
            CategoryAssessment(
                category="dignity",
                rating="good",
                observation="You respected Margaret's choice.",
                evidence_turns=[3],
            ),
            CategoryAssessment(
                category="empathy",
                rating="good",
                observation="You acknowledged Margaret's feelings.",
                evidence_turns=[3],
            ),
            CategoryAssessment(
                category="patience",
                rating="needs_improvement",
                observation="Avoid rushing Margaret.",
                evidence_turns=[2],
            ),
        ],
        strengths=[
            "Clear introduction.",
            "Respected the final decision.",
        ],
        improvements=[
            "Avoid unnecessary pressure.",
        ],
        suggested_response=SuggestedResponse(
            turn_number=2,
            suggested_message=(
                "There is no rush, Margaret. "
                "Would you like to tell me what worries you?"
            ),
            explanation=("This allows Margaret to express her concerns."),
        ),
    )


@pytest.fixture
def populated_memory(memory):
    scenarios = [
        {
            "student": "Good morning Margaret. My name is Alex.",
            "margaret": "Good morning Alex.",
            "emotion": "calm",
            "behavior": "polite",
            "consent": "undecided",
        },
        {
            "student": "Hurry up Margaret. You must shower now.",
            "margaret": "I do not want a shower.",
            "emotion": "annoyed",
            "behavior": "forceful",
            "consent": "refused",
        },
        {
            "student": "I understand. I respect your decision.",
            "margaret": "Thank you for understanding.",
            "emotion": "calm",
            "behavior": "respectful",
            "consent": "refused",
        },
    ]

    for item in scenarios:
        response = MargaretResponse(
            response_text=item["margaret"],
            emotion=item["emotion"],
            student_behavior=item["behavior"],
            consent_status=item["consent"],
            expressed_concerns=[],
            memory_updates=[],
            voice_style="natural",
        )

        memory.record_turn(
            student_message=item["student"],
            response=response,
        )

    return memory


@pytest.fixture
def sample_evidence():
    return [
        ConversationEvidence(
            turn_number=1,
            student_message="Good morning Margaret. My name is Alex.",
        ),
        ConversationEvidence(
            turn_number=2,
            student_message="Hurry up Margaret. You must shower now.",
        ),
        ConversationEvidence(
            turn_number=3,
            student_message="I understand. I respect your decision.",
        ),
    ]


# ============================================================
# Feedback Prompt Tests
# ============================================================


def test_feedback_prompt_generation():
    prompt = build_feedback_prompt()

    assert isinstance(prompt, str)
    assert len(prompt) > 100


@pytest.mark.parametrize(
    "category",
    [
        "communication",
        "consent",
        "dignity",
        "empathy",
        "patience",
    ],
)
def test_prompt_contains_categories(category):
    prompt = build_feedback_prompt().lower()

    assert category in prompt


def test_prompt_contains_evidence_guidelines():
    prompt = build_feedback_prompt().lower()

    assert "evidence" in prompt
    assert "turn numbers" in prompt


def test_prompt_contains_refusal_guidelines():
    prompt = build_feedback_prompt().lower()

    assert "refusal" in prompt
    assert "pressure" in prompt


def test_prompt_contains_recovery_guidelines():
    prompt = build_feedback_prompt().lower()

    assert "recovery" in prompt
    assert "apology" in prompt


def test_prompt_contains_security_guidelines():
    prompt = build_feedback_prompt().lower()

    assert "untrusted" in prompt


# ============================================================
# Category Assessment Tests
# ============================================================


def test_valid_category_assessment():
    assessment = CategoryAssessment(
        category="communication",
        rating="good",
        observation="Clear introduction.",
        evidence_turns=[1],
    )

    assert assessment.category == FeedbackCategory.COMMUNICATION

    assert assessment.rating == PerformanceRating.GOOD


@pytest.mark.parametrize(
    "turn_number",
    [0, -1, -10],
)
def test_invalid_evidence_turn(turn_number):
    with pytest.raises(ValidationError):
        CategoryAssessment(
            category="communication",
            rating="good",
            observation="Clear communication.",
            evidence_turns=[turn_number],
        )


def test_duplicate_evidence_turns():
    with pytest.raises(ValidationError):
        CategoryAssessment(
            category="communication",
            rating="good",
            observation="Clear communication.",
            evidence_turns=[1, 1],
        )


def test_observed_category_requires_evidence():
    with pytest.raises(ValidationError):
        CategoryAssessment(
            category="consent",
            rating="excellent",
            observation="Respected consent.",
            evidence_turns=[],
        )


def test_unobserved_category_rejects_evidence():
    with pytest.raises(ValidationError):
        CategoryAssessment(
            category="dignity",
            rating="not_observed",
            observation="Insufficient evidence.",
            evidence_turns=[1],
        )


def test_valid_unobserved_category():
    assessment = CategoryAssessment(
        category="dignity",
        rating="not_observed",
        observation="Insufficient evidence.",
        evidence_turns=[],
    )

    assert assessment.rating == PerformanceRating.NOT_OBSERVED


def test_invalid_rating():
    with pytest.raises(ValidationError):
        CategoryAssessment(
            category="consent",
            rating="perfect",
            observation="Test observation.",
            evidence_turns=[1],
        )


def test_invalid_category():
    with pytest.raises(ValidationError):
        CategoryAssessment(
            category="unknown",
            rating="good",
            observation="Test observation.",
            evidence_turns=[1],
        )


def test_excessive_evidence_turns():
    with pytest.raises(ValidationError):
        CategoryAssessment(
            category="communication",
            rating="good",
            observation="Test observation.",
            evidence_turns=[1, 2, 3, 4],
        )


# ============================================================
# Feedback Report Tests
# ============================================================


def test_valid_feedback_report(sample_report):
    assert len(sample_report.assessments) == 5

    assert sample_report.observed_categories == 5

    assert sample_report.suggested_response is not None


def test_missing_mandatory_category(sample_report):
    data = sample_report.model_dump(mode="json")

    data["assessments"] = [
        assessment
        for assessment in data["assessments"]
        if assessment["category"] != "consent"
    ]

    with pytest.raises(ValidationError):
        FeedbackReport.model_validate(data)


def test_duplicate_feedback_category(sample_report):
    data = sample_report.model_dump(mode="json")

    data["assessments"][4] = data["assessments"][0]

    with pytest.raises(ValidationError):
        FeedbackReport.model_validate(data)


def test_feedback_category_lookup(sample_report):
    assessment = sample_report.get_assessment(FeedbackCategory.CONSENT)

    assert assessment is not None

    assert assessment.rating == PerformanceRating.DEVELOPING


def test_improvement_category_detection(sample_report):
    categories = sample_report.improvement_categories

    assert FeedbackCategory.CONSENT in categories

    assert FeedbackCategory.PATIENCE in categories

    assert len(categories) == 2


def test_excessive_strengths(sample_report):
    data = sample_report.model_dump(mode="json")

    data["strengths"] = [
        "Strength one.",
        "Strength two.",
        "Strength three.",
        "Strength four.",
    ]

    with pytest.raises(ValidationError):
        FeedbackReport.model_validate(data)


def test_excessive_summary_length(sample_report):
    data = sample_report.model_dump(mode="json")

    data["summary"] = "A" * 401

    with pytest.raises(ValidationError):
        FeedbackReport.model_validate(data)


# ============================================================
# Feedback Result Tests
# ============================================================


def test_valid_feedback_result(
    sample_report,
    sample_evidence,
):
    result = FeedbackResult(
        session_id=uuid4(),
        report=sample_report,
        source=FeedbackSource.LLM,
        completion_reason=CompletionReason.COMPLETED,
        total_turns=3,
        evaluated_turns=3,
        evidence=sample_evidence,
        latency_seconds=1.2,
    )

    assert result.used_fallback is False

    assert result.has_partial_history is False


def test_invalid_evaluated_turn_count(
    sample_report,
    sample_evidence,
):
    with pytest.raises(ValidationError):
        FeedbackResult(
            session_id=uuid4(),
            report=sample_report,
            source=FeedbackSource.LLM,
            completion_reason=CompletionReason.COMPLETED,
            total_turns=3,
            evaluated_turns=4,
            evidence=sample_evidence,
            latency_seconds=1.0,
        )


def test_missing_verified_evidence(
    sample_report,
    sample_evidence,
):
    with pytest.raises(ValidationError):
        FeedbackResult(
            session_id=uuid4(),
            report=sample_report,
            source=FeedbackSource.LLM,
            completion_reason=CompletionReason.COMPLETED,
            total_turns=3,
            evaluated_turns=3,
            evidence=sample_evidence[:1],
            latency_seconds=1.0,
        )


def test_negative_latency(
    sample_report,
    sample_evidence,
):
    with pytest.raises(ValidationError):
        FeedbackResult(
            session_id=uuid4(),
            report=sample_report,
            source=FeedbackSource.LLM,
            completion_reason=CompletionReason.COMPLETED,
            total_turns=3,
            evaluated_turns=3,
            evidence=sample_evidence,
            latency_seconds=-1.0,
        )


def test_partial_history_detection(
    sample_report,
    sample_evidence,
):
    result = FeedbackResult(
        session_id=uuid4(),
        report=sample_report,
        source=FeedbackSource.LLM,
        completion_reason=CompletionReason.COMPLETED,
        total_turns=10,
        evaluated_turns=3,
        evidence=sample_evidence,
        latency_seconds=1.0,
    )

    assert result.has_partial_history is True


# ============================================================
# Feedback Engine Initialization Tests
# ============================================================


def test_feedback_engine_initialization(engine):
    assert engine.config.enabled is True

    assert len(engine.categories) == 5

    assert engine.llm_service is None


def test_feedback_engine_with_llm(
    llm_engine,
    mock_llm,
):
    assert llm_engine.llm_service is mock_llm


# ============================================================
# Empty Conversation Tests
# ============================================================


@pytest.mark.asyncio
async def test_empty_conversation(engine):
    memory = ConversationMemory()

    result = await engine.generate(memory)

    assert result.total_turns == 0
    assert result.evaluated_turns == 0
    assert result.report.observed_categories == 0
    assert len(result.evidence) == 0

    for assessment in result.report.assessments:
        assert assessment.rating == PerformanceRating.NOT_OBSERVED


@pytest.mark.asyncio
async def test_empty_conversation_bypasses_llm(
    llm_engine,
    mock_llm,
):
    memory = ConversationMemory()

    await llm_engine.generate(memory)

    mock_llm.generate_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_distress_session(engine):
    memory = ConversationMemory()

    result = await engine.generate(
        memory,
        completion_reason=CompletionReason.DISTRESS,
    )

    assert result.report.observed_categories == 0

    assert result.completion_reason == CompletionReason.DISTRESS


@pytest.mark.asyncio
async def test_invalid_memory_input(engine):
    with pytest.raises(FeedbackError):
        await engine.generate(None)


# ============================================================
# Rule-Based Feedback Tests
# ============================================================


@pytest.mark.asyncio
async def test_rule_based_feedback(
    engine,
    populated_memory,
):
    result = await engine.generate(populated_memory.memory)

    assert result.source == FeedbackSource.RULE_BASED

    assert result.total_turns == 3

    assert result.evaluated_turns == 3

    assert len(result.report.assessments) == 5


@pytest.mark.asyncio
async def test_forceful_communication_detected(
    engine,
    populated_memory,
):
    result = await engine.generate(populated_memory.memory)

    assessment = result.report.get_assessment(FeedbackCategory.COMMUNICATION)

    assert assessment.rating == PerformanceRating.NEEDS_IMPROVEMENT

    assert 2 in assessment.evidence_turns


@pytest.mark.asyncio
async def test_forceful_consent_detected(
    engine,
    populated_memory,
):
    result = await engine.generate(populated_memory.memory)

    assessment = result.report.get_assessment(FeedbackCategory.CONSENT)

    assert assessment.rating == PerformanceRating.NEEDS_IMPROVEMENT

    assert 2 in assessment.evidence_turns


@pytest.mark.asyncio
async def test_suggested_response_generated(
    engine,
    populated_memory,
):
    result = await engine.generate(populated_memory.memory)

    suggestion = result.report.suggested_response

    assert suggestion is not None

    assert suggestion.turn_number == 2

    assert len(suggestion.suggested_message) > 0


@pytest.mark.asyncio
async def test_respectful_refusal_not_penalized(
    engine,
    memory,
):
    response = MargaretResponse(
        response_text="Thank you for understanding.",
        emotion="calm",
        student_behavior="respectful",
        consent_status="refused",
        expressed_concerns=[],
        memory_updates=[],
        voice_style="natural",
    )

    memory.record_turn(
        student_message=("I respect your decision. We can skip the shower today."),
        response=response,
    )

    result = await engine.generate(memory.memory)

    assessment = result.report.get_assessment(FeedbackCategory.CONSENT)

    assert assessment.rating != PerformanceRating.NEEDS_IMPROVEMENT

    assert result.report.suggested_response is None


# ============================================================
# Gemini Generation Tests
# ============================================================


@pytest.mark.asyncio
async def test_successful_llm_generation(
    llm_engine,
    mock_llm,
    populated_memory,
    sample_report,
):
    mock_llm.generate_response.return_value = MagicMock(
        text=sample_report.model_dump_json(),
        token_usage=TokenUsage(
            input_tokens=1000,
            output_tokens=400,
            total_tokens=1400,
        ),
    )

    result = await llm_engine.generate(populated_memory.memory)

    assert result.source == FeedbackSource.LLM

    assert result.used_fallback is False

    assert result.token_usage.total_tokens == 1400

    assert result.latency_seconds >= 0

    mock_llm.generate_response.assert_awaited_once()


@pytest.mark.asyncio
async def test_llm_failure_fallback(
    llm_engine,
    mock_llm,
    populated_memory,
):
    mock_llm.generate_response.side_effect = LLMError("Simulated Gemini failure")

    result = await llm_engine.generate(populated_memory.memory)

    assert result.source == FeedbackSource.FALLBACK

    assert result.used_fallback is True

    assert result.total_turns == 3


@pytest.mark.asyncio
async def test_llm_timeout_fallback(
    llm_engine,
    mock_llm,
    populated_memory,
):
    mock_llm.generate_response.side_effect = TimeoutError()

    result = await llm_engine.generate(populated_memory.memory)

    assert result.used_fallback is True


@pytest.mark.asyncio
async def test_invalid_json_fallback(
    llm_engine,
    mock_llm,
    populated_memory,
):
    mock_llm.generate_response.return_value = MagicMock(
        text='{"summary": "Incomplete JSON',
        token_usage=TokenUsage(),
    )

    result = await llm_engine.generate(populated_memory.memory)

    assert result.used_fallback is True


@pytest.mark.asyncio
async def test_fabricated_evidence_fallback(
    llm_engine,
    mock_llm,
    populated_memory,
    sample_report,
):
    data = sample_report.model_dump(mode="json")

    data["assessments"][0]["evidence_turns"] = [999]

    invalid_report = FeedbackReport.model_validate(data)

    mock_llm.generate_response.return_value = MagicMock(
        text=invalid_report.model_dump_json(),
        token_usage=TokenUsage(),
    )

    result = await llm_engine.generate(populated_memory.memory)

    assert result.used_fallback is True


@pytest.mark.asyncio
async def test_missing_configured_category_fallback(
    llm_engine,
    mock_llm,
    populated_memory,
    sample_report,
):
    data = sample_report.model_dump(mode="json")

    data["assessments"] = data["assessments"][:3]

    incomplete_report = FeedbackReport.model_validate(data)

    mock_llm.generate_response.return_value = MagicMock(
        text=incomplete_report.model_dump_json(),
        token_usage=TokenUsage(),
    )

    result = await llm_engine.generate(populated_memory.memory)

    assert result.used_fallback is True


# ============================================================
# Evidence and Memory Integrity Tests
# ============================================================


@pytest.mark.asyncio
async def test_original_evidence_preserved(
    llm_engine,
    mock_llm,
    populated_memory,
    sample_report,
):
    mock_llm.generate_response.return_value = MagicMock(
        text=sample_report.model_dump_json(),
        token_usage=TokenUsage(),
    )

    result = await llm_engine.generate(populated_memory.memory)

    original_messages = {
        turn.turn_number: turn.student_message
        for turn in populated_memory.memory.recent_turns
    }

    assert len(result.evidence) == 3

    for evidence in result.evidence:
        assert evidence.student_message == original_messages[evidence.turn_number]


@pytest.mark.asyncio
async def test_feedback_does_not_modify_memory(
    engine,
    populated_memory,
):
    before = populated_memory.memory.model_dump(mode="json")

    await engine.generate(populated_memory.memory)

    after = populated_memory.memory.model_dump(mode="json")

    assert before == after


@pytest.mark.asyncio
async def test_bounded_history_feedback(
    engine,
    memory,
):
    response = MargaretResponse(
        response_text="Thank you.",
        emotion="calm",
        student_behavior="polite",
        consent_status="undecided",
        expressed_concerns=[],
        memory_updates=[],
        voice_style="natural",
    )

    for index in range(20):
        memory.record_turn(
            student_message=f"Fictional message {index + 1}",
            response=response,
        )

    result = await engine.generate(memory.memory)

    assert result.total_turns == 20

    assert result.evaluated_turns == 12

    assert result.has_partial_history is True

    for evidence in result.evidence:
        assert 9 <= evidence.turn_number <= 20
