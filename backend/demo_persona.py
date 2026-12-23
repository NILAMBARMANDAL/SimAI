import asyncio
import time

from simal.components.persona_engine import PersonaEngine
from simal.config.configuration import ConfigurationManager
from simal.exception import PersonaError
from simal.services.llm_service import LLMService


def display_scenario() -> None:
    """Display the scenario before starting the conversation."""

    print("\n" + "=" * 65)
    print("SimAI - Margaret Persona Playground")
    print("=" * 65)

    print("\nSCENARIO BRIEFING")
    print("-" * 65)

    print("Margaret Wilson is an 82-year-old resident with mild memory loss.")

    print("She is sitting comfortably with her morning cup of tea.")

    print("You have been asked to assist her with her morning shower.")

    print("Margaret has previously expressed reluctance towards showering.")

    print("\nYOUR OBJECTIVES")
    print("-" * 65)

    print("1. Introduce yourself appropriately.")
    print("2. Establish rapport with Margaret.")
    print("3. Understand her concerns.")
    print("4. Communicate with empathy and patience.")
    print("5. Respect her consent, privacy and dignity.")
    print("6. Respect her decision, including refusal.")

    print("\nINSTRUCTIONS")
    print("-" * 65)

    print("Use fictional dialogue only.")
    print("Type 'exit', 'quit' or 'stop' to finish.")
    print("You may end the simulation at any time.")

    print("\n" + "=" * 65)
    print("SIMULATION STARTED")
    print("=" * 65)

    print("\nMargaret is waiting for you to begin.")
    print("Start the conversation when you are ready.")


def clean_input(message: str) -> str:
    """Remove accidental control characters from user input."""

    return "".join(
        character for character in message if character.isprintable()
    ).strip()


def display_analysis(result) -> None:
    """Display structured response details for development."""

    response = result.response

    print("\n--- Internal Analysis ---")

    print("Emotion:", response.emotion)

    print(
        "Student behaviour:",
        response.student_behavior,
    )

    print(
        "Consent status:",
        response.consent_status,
    )

    print(
        "Voice style:",
        response.voice_style,
    )

    print(
        "Concerns:",
        [item.value for item in response.expressed_concerns],
    )

    print(
        "Memory updates:",
        [item.model_dump(mode="json") for item in response.memory_updates],
    )

    print("\n--- Performance Metrics ---")

    print(
        "Latency:",
        result.latency_seconds,
        "seconds",
    )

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

    print(
        "Attempts:",
        result.attempts,
    )

    print("-" * 65)


def display_statistics(
    total_turns: int,
    total_tokens: int,
    total_input_tokens: int,
    total_output_tokens: int,
    total_latency: float,
    session_duration: float,
    failed_requests: int,
) -> None:
    """Display overall session performance statistics."""

    print("\n" + "=" * 65)
    print("SESSION STATISTICS")
    print("=" * 65)

    print("Successful turns:", total_turns)
    print("Failed requests:", failed_requests)

    print(
        "Session duration:",
        round(session_duration, 2),
        "seconds",
    )

    print("Reported input tokens:", total_input_tokens)

    print("Reported output tokens:", total_output_tokens)

    print("Reported total tokens:", total_tokens)

    if total_turns:
        print(
            "Average tokens per turn:",
            round(total_tokens / total_turns, 2),
        )

        print(
            "Average response latency:",
            round(total_latency / total_turns, 3),
            "seconds",
        )

    print("\nSimulation completed.")
    print("=" * 65)


async def main() -> None:
    """Run the interactive Margaret persona simulation."""

    manager = ConfigurationManager()

    service = LLMService(manager)

    total_tokens = 0
    total_input_tokens = 0
    total_output_tokens = 0

    total_latency = 0.0

    total_turns = 0
    failed_requests = 0

    session_start = time.perf_counter()

    try:
        engine = PersonaEngine(
            manager=manager,
            llm_service=service,
        )

        display_scenario()

        while True:
            try:
                message = input("\nStudent: ")

                message = clean_input(message)

                if message.lower() in {
                    "exit",
                    "quit",
                    "stop",
                }:
                    print("\nEnding simulation...")
                    break

                if not message:
                    print("Please enter a valid message.")
                    continue

                print("\nMargaret is thinking...")

                result = await engine.generate(student_message=message)

                response = result.response

                total_turns += 1

                total_latency += result.latency_seconds

                total_input_tokens += result.token_usage.input_tokens or 0

                total_output_tokens += result.token_usage.output_tokens or 0

                total_tokens += result.token_usage.total_tokens or 0

                print("\nMargaret:")
                print(response.response_text)

                display_analysis(result)

            except PersonaError as error:
                failed_requests += 1

                print("\nPersona error:", error)

                print("Unable to generate a response. Please try again.")

            except (KeyboardInterrupt, EOFError):
                print("\nSimulation interrupted.")
                break

    finally:
        session_duration = time.perf_counter() - session_start

        await service.close()

        display_statistics(
            total_turns=total_turns,
            total_tokens=total_tokens,
            total_input_tokens=total_input_tokens,
            total_output_tokens=total_output_tokens,
            total_latency=total_latency,
            session_duration=session_duration,
            failed_requests=failed_requests,
        )


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nApplication closed.")
