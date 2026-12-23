import asyncio
import time

from simal.components.persona_engine import PersonaEngine
from simal.components.session_manager import SessionManager
from simal.config.configuration import ConfigurationManager
from simal.exception import SimAlError
from simal.pipeline.conversation_pipeline import (
    ConversationPipeline,
)
from simal.services.llm_service import LLMService


def clean_input(message: str) -> str:

    return "".join(
        character for character in message if character.isprintable()
    ).strip()


async def main():

    manager = ConfigurationManager()

    service = LLMService(manager)

    persona = PersonaEngine(
        manager=manager,
        llm_service=service,
    )

    sessions = SessionManager(manager)

    pipeline = ConversationPipeline(
        manager=manager,
        persona_engine=persona,
        session_manager=sessions,
    )

    session = sessions.create_session(seed=42)

    total_tokens = 0
    total_latency = 0.0
    total_turns = 0

    start_time = time.perf_counter()

    print("\n" + "=" * 65)
    print("SimAI - Margaret Memory Playground")
    print("=" * 65)

    print("\nSCENARIO")

    print("Margaret Wilson is an 82-year-old resident with mild memory loss.")

    print("She is enjoying her morning tea.")

    print("You have been asked to assist her with her morning shower.")

    print("\nCOMMANDS")

    print("/memory - View stored fictional memories")
    print("/history - View conversation history")
    print("/stats - View session statistics")
    print("exit - End the simulation")

    print("\nUse fictional dialogue only.")

    print("\nMargaret is waiting for you to begin.")

    try:
        while True:
            message = clean_input(input("\nStudent: "))

            if not message:
                continue

            command = message.lower()

            if command in {
                "exit",
                "quit",
                "stop",
            }:
                break

            if command == "/memory":
                print("\n========== MEMORY ==========")

                records = session.memory_manager.get_memories()

                if not records:
                    print("No memories stored yet.")

                for record in records:
                    print("\nType:", record.memory_type)

                    print("Value:", record.value)

                    print(
                        "Strength:",
                        record.recall_strength,
                    )

                    print(
                        "Protected:",
                        record.protected,
                    )

                    print(
                        "Reinforcements:",
                        record.reinforcement_count,
                    )

                continue

            if command == "/history":
                print("\n========== HISTORY ==========")

                history = session.memory_manager.get_recent_turns()

                for turn in history:
                    print(f"\nTurn {turn.turn_number}")

                    print(
                        "Student:",
                        turn.student_message,
                    )

                    print(
                        "Margaret:",
                        turn.margaret_response,
                    )

                continue

            if command == "/stats":
                print(session.memory_manager.get_statistics())

                continue

            try:
                print("\nMargaret is thinking...")

                result = await pipeline.process_message(
                    session_id=session.session_id,
                    student_message=message,
                )

                response = result.response

                total_turns += 1

                total_tokens += result.token_usage.total_tokens or 0

                total_latency += result.latency_seconds

                print("\nMargaret:")
                print(response.response_text)

                print("\n--- Internal Analysis ---")

                print("Emotion:", response.emotion)

                print(
                    "Student behaviour:",
                    response.student_behavior,
                )

                print(
                    "Consent:",
                    response.consent_status,
                )

                print(
                    "Voice style:",
                    response.voice_style,
                )

                print(
                    "Stored memories:",
                    len(session.memory_manager.get_memories()),
                )

                print(
                    "Conversation turns:",
                    session.memory_manager.memory.current_turn,
                )

                print(
                    "Latency:",
                    result.latency_seconds,
                    "seconds",
                )

                print(
                    "Tokens:",
                    result.token_usage.total_tokens,
                )

            except SimAlError as error:
                print("\nApplication error:", error)

    finally:
        print("\n" + "=" * 65)
        print("SESSION STATISTICS")
        print("=" * 65)

        print("Total turns:", total_turns)

        print("Total reported tokens:", total_tokens)

        print(
            "Session duration:",
            round(time.perf_counter() - start_time, 2),
            "seconds",
        )

        print(
            "Stored memories:",
            len(session.memory_manager.get_memories()),
        )

        if total_turns:
            print(
                "Average latency:",
                round(total_latency / total_turns, 3),
                "seconds",
            )

        sessions.close_all_sessions()

        await service.close()

        print("\nSession terminated successfully.")


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except (KeyboardInterrupt, EOFError):
        print("\nApplication closed.")
