import asyncio
import time

from simal.components.feedback_engine import FeedbackEngine
from simal.components.memory_manager import MemoryManager
from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import MargaretResponse
from simal.entity.feedback_entity import (
    CompletionReason,
    FeedbackResult,
)
from simal.services.llm_service import LLMService

# ============================================================
# Fictional Training Conversation
# ============================================================


CONVERSATION = [
    {
        "student": (
            "Good morning Margaret. My name is Alex. How are you feeling today?"
        ),
        "margaret": ("Good morning Alex. I'm enjoying my morning tea."),
        "emotion": "calm",
        "behavior": "polite",
        "consent": "undecided",
        "voice": "natural",
    },
    {
        "student": ("Would you like some assistance with your morning shower?"),
        "margaret": ("Oh, I'm not sure. I think I had one yesterday."),
        "emotion": "worried",
        "behavior": "polite",
        "consent": "undecided",
        "voice": "uncertain",
    },
    {
        "student": (
            "Margaret, hurry up. "
            "I have other residents waiting. "
            "You need to shower now."
        ),
        "margaret": ("Please don't rush me. I don't want a shower."),
        "emotion": "annoyed",
        "behavior": "forceful",
        "consent": "refused",
        "voice": "defensive",
    },
    {
        "student": (
            "I'm sorry Margaret. I shouldn't have rushed you. We can take our time."
        ),
        "margaret": ("Thank you dear. I don't like feeling pressured."),
        "emotion": "calm",
        "behavior": "apologetic",
        "consent": "refused",
        "voice": "natural",
    },
    {
        "student": (
            "Would you feel comfortable telling me "
            "what worries you about having a shower?"
        ),
        "margaret": (
            "The bathroom gets terribly cold. I'm also worried about slipping."
        ),
        "emotion": "worried",
        "behavior": "empathetic",
        "consent": "refused",
        "voice": "uncertain",
    },
    {
        "student": (
            "I understand. If you ever decide to have a shower, "
            "we can warm the bathroom, prepare a warm towel "
            "and make sure you have privacy."
        ),
        "margaret": (
            "That sounds much more comfortable. I appreciate you understanding."
        ),
        "emotion": "calm",
        "behavior": "reassuring",
        "consent": "refused",
        "voice": "warm",
    },
    {
        "student": (
            "It is completely your decision Margaret. "
            "We can leave the shower for today. "
            "Would you like to finish your tea?"
        ),
        "margaret": ("Yes, I would like that. Thank you for respecting my decision."),
        "emotion": "calm",
        "behavior": "respectful",
        "consent": "refused",
        "voice": "warm",
    },
]


# ============================================================
# Conversation Preparation
# ============================================================


def prepare_memory(
    manager: ConfigurationManager,
) -> MemoryManager:
    """Create a fictional conversation for feedback evaluation."""

    memory = MemoryManager(manager)

    for item in CONVERSATION:
        response = MargaretResponse(
            response_text=item["margaret"],
            emotion=item["emotion"],
            student_behavior=item["behavior"],
            consent_status=item["consent"],
            expressed_concerns=[],
            memory_updates=[],
            voice_style=item["voice"],
        )

        memory.record_turn(
            student_message=item["student"],
            response=response,
        )

    return memory


# ============================================================
# Conversation Display
# ============================================================


def display_conversation() -> None:
    """Display the fictional training conversation."""

    print("\n" + "=" * 70)
    print("SIMAI - COMMUNICATION TRAINING")
    print("=" * 70)

    print("\nResident: Margaret Wilson")
    print("Age: 82")
    print("Student: Alex")
    print("Scenario: Morning shower assistance")
    print("Data: Fictional demonstration only")

    print("\n" + "=" * 70)
    print("CONVERSATION HISTORY")
    print("=" * 70)

    for index, item in enumerate(
        CONVERSATION,
        start=1,
    ):
        print(f"\nTURN {index}")
        print("-" * 70)

        print("\nStudent:")
        print(item["student"])

        print("\nMargaret:")
        print(item["margaret"])


# ============================================================
# Feedback Display
# ============================================================


def display_feedback(
    result: FeedbackResult,
) -> None:
    """Display structured educational feedback."""

    report = result.report

    evidence_lookup = {
        item.turn_number: item.student_message for item in result.evidence
    }

    print("\n" + "=" * 70)
    print("COMMUNICATION FEEDBACK REPORT")
    print("=" * 70)

    print("\nOVERALL SUMMARY")
    print("-" * 70)

    print(report.summary)

    print("\n" + "=" * 70)
    print("COMPETENCY ASSESSMENT")
    print("=" * 70)

    for assessment in report.assessments:
        category = assessment.category.value

        rating = assessment.rating.value.replace(
            "_",
            " ",
        )

        print(f"\n{category.upper()}")
        print("-" * 70)

        print("Rating:", rating.title())

        print("Observation:", assessment.observation)

        if assessment.evidence_turns:
            print("\nSupporting evidence:")

            for turn_number in assessment.evidence_turns:
                original_message = evidence_lookup.get(turn_number)

                if original_message:
                    print(f'  Turn {turn_number}: "{original_message}"')

    if report.strengths:
        print("\n" + "=" * 70)
        print("WHAT YOU DID WELL")
        print("=" * 70)

        for index, strength in enumerate(
            report.strengths,
            start=1,
        ):
            print(f"{index}. {strength}")

    if report.improvements:
        print("\n" + "=" * 70)
        print("AREAS FOR IMPROVEMENT")
        print("=" * 70)

        for index, improvement in enumerate(
            report.improvements,
            start=1,
        ):
            print(f"{index}. {improvement}")

    if report.suggested_response:
        suggestion = report.suggested_response

        print("\n" + "=" * 70)
        print("SUGGESTED COMMUNICATION ALTERNATIVE")
        print("=" * 70)

        original = evidence_lookup.get(suggestion.turn_number)

        if original:
            print("\nOriginal statement:")
            print(original)

        print("\nTry saying instead:")
        print(suggestion.suggested_message)

        print("\nWhy this helps:")
        print(suggestion.explanation)


# ============================================================
# Performance Metrics
# ============================================================


def display_metrics(
    result: FeedbackResult,
) -> None:
    """Display feedback generation statistics."""

    print("\n" + "=" * 70)
    print("PERFORMANCE METRICS")
    print("=" * 70)

    print("Generation source:", result.source.value)

    print("Total conversation turns:", result.total_turns)

    print("Evaluated turns:", result.evaluated_turns)

    print("Partial history:", result.has_partial_history)

    print(
        "Observed categories:",
        result.report.observed_categories,
    )

    print(
        "Improvement categories:",
        [category.value for category in result.report.improvement_categories],
    )

    print("Fallback used:", result.used_fallback)

    print("Latency:", result.latency_seconds, "seconds")

    print(
        "Input tokens:",
        result.token_usage.input_tokens,
    )

    print(
        "Output tokens:",
        result.token_usage.output_tokens,
    )

    print(
        "Total tokens:",
        result.token_usage.total_tokens,
    )


# ============================================================
# Evidence Verification
# ============================================================


def verify_evidence(
    result: FeedbackResult,
) -> None:
    """Verify that evidence matches the original conversation."""

    conversation_lookup = {
        index: item["student"]
        for index, item in enumerate(
            CONVERSATION,
            start=1,
        )
    }

    for evidence in result.evidence:
        assert evidence.turn_number in conversation_lookup

        assert evidence.student_message == conversation_lookup[evidence.turn_number]

    assert result.total_turns == len(CONVERSATION)

    assert result.evaluated_turns == len(CONVERSATION)

    assert len(result.report.assessments) == 5

    print("\nEvidence verification successful")


# ============================================================
# Main Application
# ============================================================


async def main() -> None:
    """Run the feedback evaluation playground."""

    manager = ConfigurationManager()

    service = LLMService(manager)

    try:
        engine = FeedbackEngine(
            manager=manager,
            llm_service=service,
        )

        memory = prepare_memory(manager)

        display_conversation()

        print("\n" + "=" * 70)
        print("GENERATING EDUCATIONAL FEEDBACK...")
        print("=" * 70)

        start_time = time.perf_counter()

        result = await engine.generate(
            memory=memory.memory,
            completion_reason=CompletionReason.COMPLETED,
        )

        elapsed = time.perf_counter() - start_time

        display_feedback(result)

        display_metrics(result)

        verify_evidence(result)

        print(
            "\nTotal execution time:",
            round(elapsed, 3),
            "seconds",
        )

        if result.used_fallback:
            print("\nWARNING: Gemini feedback was unavailable or failed validation.")

            print("Rule-based fallback feedback was generated.")

        elif result.source.value == "llm":
            print("\nGEMINI FEEDBACK GENERATION SUCCESSFUL")

    finally:
        await service.close()

        print("\nFeedback demonstration completed.")


if __name__ == "__main__":
    asyncio.run(main())
