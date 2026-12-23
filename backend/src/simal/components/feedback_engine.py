import json
import time

from pydantic import ValidationError

from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import StudentBehavior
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
from simal.entity.memory_entity import (
    ConversationMemory,
    ConversationTurn,
)
from simal.exception import FeedbackError, LLMError
from simal.prompts.feedback_prompt import build_feedback_prompt
from simal.services.llm_service import LLMService


class FeedbackEngine:
    """Generate educational feedback from conversation history."""

    def __init__(
        self,
        manager: ConfigurationManager,
        llm_service: LLMService | None = None,
    ) -> None:

        self.manager = manager

        self.logger = manager.logger

        self.config = manager.params.feedback

        self.llm_service = llm_service

        self.system_prompt = build_feedback_prompt()

        self.categories = [
            FeedbackCategory(category) for category in self.config.assessment_categories
        ]

        self.logger.info(
            "Feedback engine initialized | categories=%d | llm_enabled=%s",
            len(self.categories),
            self.llm_service is not None,
        )

    # ========================================================
    # Conversation Preparation
    # ========================================================

    def _prepare_conversation(
        self,
        memory: ConversationMemory,
        turns: list[ConversationTurn],
        completion_reason: CompletionReason,
    ) -> str:
        """Prepare fictional conversation data for evaluation."""

        conversation = [
            {
                "turn_number": turn.turn_number,
                "student_message": turn.student_message,
                "margaret_response": turn.margaret_response,
                "student_behavior": turn.student_behavior.value,
                "emotion": turn.emotion.value,
                "consent_status": turn.consent_status.value,
            }
            for turn in turns
        ]

        payload = {
            "scenario": {
                "resident": "Margaret Wilson",
                "age": 82,
                "condition": "Mild memory loss",
                "task": "Morning shower assistance",
            },
            "completion_reason": completion_reason.value,
            "total_turns": memory.current_turn,
            "evaluated_turns": len(turns),
            "partial_history": (len(turns) < memory.current_turn),
            "assessment_categories": [category.value for category in self.categories],
            "output_options": {
                "include_strengths": (self.config.include_strengths),
                "include_improvements": (self.config.include_improvements),
                "include_example_responses": (self.config.include_example_responses),
            },
            "conversation": conversation,
        }

        return json.dumps(
            payload,
            ensure_ascii=False,
        )

    # ========================================================
    # Evidence Validation
    # ========================================================

    def _extract_evidence(
        self,
        report: FeedbackReport,
        turns: list[ConversationTurn],
    ) -> list[ConversationEvidence]:
        """Retrieve original student statements from memory."""

        turn_lookup = {turn.turn_number: turn for turn in turns}

        referenced_turns = {
            number
            for assessment in report.assessments
            for number in assessment.evidence_turns
        }

        if report.suggested_response is not None:
            referenced_turns.add(report.suggested_response.turn_number)

        evidence = []

        for number in sorted(referenced_turns):
            if number not in turn_lookup:
                raise FeedbackError(
                    "Feedback references an unavailable conversation turn"
                )

            turn = turn_lookup[number]

            evidence.append(
                ConversationEvidence(
                    turn_number=number,
                    student_message=turn.student_message,
                )
            )

        return evidence

    # ========================================================
    # Report Validation
    # ========================================================

    def _validate_report(
        self,
        report: FeedbackReport,
    ) -> FeedbackReport:
        """Ensure every configured competency was evaluated."""

        received_categories = {assessment.category for assessment in report.assessments}

        expected_categories = set(self.categories)

        if received_categories != expected_categories:
            raise FeedbackError(
                "Feedback does not match configured assessment categories"
            )

        return report

    # ========================================================
    # Empty Conversation Handling
    # ========================================================

    def _empty_report(
        self,
        completion_reason: CompletionReason,
    ) -> FeedbackReport:
        """Handle sessions with insufficient conversation data."""

        if completion_reason in {
            CompletionReason.DISTRESS,
            CompletionReason.TRAINER_REQUEST,
        }:
            summary = (
                "You paused the exercise to seek support. "
                "There is not enough conversation to provide "
                "a communication assessment."
            )

        else:
            summary = (
                "There was not enough conversation to assess "
                "your communication skills. You can try the "
                "simulation again when you are ready."
            )

        assessments = [
            CategoryAssessment(
                category=category,
                rating=PerformanceRating.NOT_OBSERVED,
                observation=("Insufficient conversation evidence."),
                evidence_turns=[],
            )
            for category in self.categories
        ]

        return FeedbackReport(
            summary=summary,
            assessments=assessments,
            strengths=[],
            improvements=[],
            suggested_response=None,
        )

    # ========================================================
    # Rule-Based Fallback
    # ========================================================

    def _fallback_report(
        self,
        turns: list[ConversationTurn],
    ) -> FeedbackReport:
        """Generate limited feedback without an LLM request."""

        positive_behaviors = {
            StudentBehavior.POLITE,
            StudentBehavior.EMPATHETIC,
            StudentBehavior.REASSURING,
            StudentBehavior.RESPECTFUL,
        }

        pressure_behaviors = {
            StudentBehavior.FORCEFUL,
            StudentBehavior.RUSHED,
            StudentBehavior.DISRESPECTFUL,
            StudentBehavior.DISMISSIVE,
        }

        positive_turns = [
            turn for turn in turns if turn.student_behavior in positive_behaviors
        ]

        pressure_turns = [
            turn for turn in turns if turn.student_behavior in pressure_behaviors
        ]

        empathetic_turns = [
            turn
            for turn in turns
            if turn.student_behavior
            in {
                StudentBehavior.EMPATHETIC,
                StudentBehavior.REASSURING,
            }
        ]

        assessments = []

        strengths = []

        improvements = []

        suggestion = None

        for category in self.categories:
            rating = PerformanceRating.NOT_OBSERVED

            observation = "Insufficient evidence for a reliable assessment."

            evidence_turns = []

            if category == FeedbackCategory.COMMUNICATION:
                if pressure_turns:
                    rating = PerformanceRating.NEEDS_IMPROVEMENT

                    observation = (
                        "Some statements placed pressure on Margaret. "
                        "Use calmer, more respectful language."
                    )

                    evidence_turns = [turn.turn_number for turn in pressure_turns[:3]]

                elif positive_turns:
                    rating = PerformanceRating.GOOD

                    observation = "You used polite or supportive language."

                    evidence_turns = [turn.turn_number for turn in positive_turns[:3]]

            elif category == FeedbackCategory.EMPATHY:
                if empathetic_turns:
                    rating = PerformanceRating.GOOD

                    observation = (
                        "You offered reassurance or acknowledged Margaret's feelings."
                    )

                    evidence_turns = [turn.turn_number for turn in empathetic_turns[:3]]

            elif category == FeedbackCategory.PATIENCE:
                rushed_turns = [
                    turn
                    for turn in pressure_turns
                    if turn.student_behavior
                    in {
                        StudentBehavior.RUSHED,
                        StudentBehavior.FORCEFUL,
                    }
                ]

                if rushed_turns:
                    rating = PerformanceRating.NEEDS_IMPROVEMENT

                    observation = "Allow Margaret more time to make her own decisions."

                    evidence_turns = [turn.turn_number for turn in rushed_turns[:3]]

            elif category == FeedbackCategory.CONSENT:
                coercive_turns = [
                    turn
                    for turn in turns
                    if turn.student_behavior == StudentBehavior.FORCEFUL
                ]

                if coercive_turns:
                    rating = PerformanceRating.NEEDS_IMPROVEMENT

                    observation = (
                        "Avoid forceful instructions and ask "
                        "for permission before proceeding."
                    )

                    evidence_turns = [turn.turn_number for turn in coercive_turns[:3]]

            elif category == FeedbackCategory.DIGNITY:
                disrespectful_turns = [
                    turn
                    for turn in turns
                    if turn.student_behavior == StudentBehavior.DISRESPECTFUL
                ]

                if disrespectful_turns:
                    rating = PerformanceRating.NEEDS_IMPROVEMENT

                    observation = (
                        "Use language that respects Margaret's "
                        "independence and dignity."
                    )

                    evidence_turns = [
                        turn.turn_number for turn in disrespectful_turns[:3]
                    ]

            assessments.append(
                CategoryAssessment(
                    category=category,
                    rating=rating,
                    observation=observation,
                    evidence_turns=evidence_turns,
                )
            )

        if positive_turns and self.config.include_strengths:
            strengths.append("You demonstrated supportive or polite communication.")

        if pressure_turns and self.config.include_improvements:
            improvements.append(
                "Reduce pressure and allow Margaret time to express her preferences."
            )

        if pressure_turns and self.config.include_example_responses:
            suggestion = SuggestedResponse(
                turn_number=pressure_turns[0].turn_number,
                suggested_message=(
                    "There is no rush, Margaret. "
                    "Would you like to tell me "
                    "what is worrying you?"
                ),
                explanation=(
                    "This encourages open communication "
                    "while respecting Margaret's choices."
                ),
            )

        if pressure_turns:
            summary = (
                "Some of your communication introduced pressure. "
                "Give Margaret time, ask permission and "
                "respect her choices."
            )

        elif positive_turns:
            summary = (
                "You used supportive language during the conversation. "
                "Continue offering choices and checking consent."
            )

        else:
            summary = (
                "Limited feedback is available from this conversation. "
                "Focus on clear communication, consent and dignity."
            )

        return FeedbackReport(
            summary=summary,
            assessments=assessments,
            strengths=strengths,
            improvements=improvements,
            suggested_response=suggestion,
        )

    # ========================================================
    # Gemini Feedback Generation
    # ========================================================

    async def _generate_llm_report(
        self,
        memory: ConversationMemory,
        turns: list[ConversationTurn],
        completion_reason: CompletionReason,
    ) -> tuple[FeedbackReport, TokenUsage]:
        """Generate structured educational feedback using Gemini."""

        if self.llm_service is None:
            raise FeedbackError("LLM service is unavailable")

        payload = self._prepare_conversation(
            memory=memory,
            turns=turns,
            completion_reason=completion_reason,
        )

        result = await self.llm_service.generate_response(
            system_prompt=self.system_prompt,
            user_message=payload,
            response_schema=FeedbackReport,
        )

        report = FeedbackReport.model_validate_json(result.text)

        report = self._validate_report(report)

        return report, result.token_usage

    # ========================================================
    # Main Feedback Generation
    # ========================================================

    async def generate(
        self,
        memory: ConversationMemory,
        completion_reason: CompletionReason = (CompletionReason.COMPLETED),
    ) -> FeedbackResult:
        """Generate validated feedback for a simulation session."""

        if not isinstance(memory, ConversationMemory):
            raise FeedbackError("A valid conversation memory is required")

        start_time = time.perf_counter()

        # Snapshot memory before asynchronous processing.

        snapshot = memory.model_copy(deep=True)

        turns = list(snapshot.recent_turns)

        usage = TokenUsage()

        source = FeedbackSource.RULE_BASED

        if not turns:
            report = self._empty_report(completion_reason)

            evidence = []

        elif self.llm_service is None:
            report = self._fallback_report(turns)

            evidence = self._extract_evidence(
                report,
                turns,
            )

        else:
            try:
                report, usage = await self._generate_llm_report(
                    memory=snapshot,
                    turns=turns,
                    completion_reason=completion_reason,
                )

                evidence = self._extract_evidence(
                    report,
                    turns,
                )

                source = FeedbackSource.LLM

            except (
                LLMError,
                FeedbackError,
                ValidationError,
                TimeoutError,
                ValueError,
            ) as error:
                self.logger.warning(
                    "Feedback generation fallback | error=%s",
                    type(error).__name__,
                )

                report = self._fallback_report(turns)

                evidence = self._extract_evidence(
                    report,
                    turns,
                )

                source = FeedbackSource.FALLBACK

        latency = time.perf_counter() - start_time

        result = FeedbackResult(
            session_id=snapshot.session_id,
            report=report,
            source=source,
            completion_reason=completion_reason,
            total_turns=snapshot.current_turn,
            evaluated_turns=len(turns),
            evidence=evidence,
            latency_seconds=round(latency, 3),
            token_usage=usage,
        )

        self.logger.info(
            "Feedback generated | source=%s | turns=%d | categories=%d | latency=%.3fs",
            source.value,
            len(turns),
            len(report.assessments),
            latency,
        )

        return result
