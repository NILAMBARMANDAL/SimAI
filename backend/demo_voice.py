import asyncio
import time
import tkinter as tk
import winsound
from contextlib import AsyncExitStack
from pathlib import Path
from tkinter import filedialog

from simal.components.persona_engine import PersonaEngine
from simal.components.safety_engine import SafetyEngine
from simal.components.session_manager import SessionManager
from simal.config.configuration import ConfigurationManager
from simal.entity.simulation_entity import SimulationStatus
from simal.exception import SimAlError
from simal.pipeline.conversation_pipeline import ConversationPipeline
from simal.pipeline.simulation_pipeline import SimulationPipeline
from simal.pipeline.voice_pipeline import VoiceConversationPipeline
from simal.services.llm_service import LLMService
from simal.services.stt_service import SpeechToTextService
from simal.services.tts_service import TextToSpeechService

# ============================================================
# Scenario Briefing
# ============================================================


def print_briefing() -> None:

    print("\n" + "=" * 70)
    print("SimAI - Interactive Voice Simulation")
    print("=" * 70)

    print("\nSCENARIO BRIEFING")
    print("-" * 70)

    print("Margaret Wilson is an 82-year-old resident")
    print("with mild memory loss.")

    print("\nShe is sitting comfortably with her morning tea.")

    print("You have been asked to assist Margaret")
    print("with her morning shower.")

    print("\nYOUR OBJECTIVES")
    print("-" * 70)

    print("1. Introduce yourself appropriately.")
    print("2. Establish rapport with Margaret.")
    print("3. Understand her concerns.")
    print("4. Communicate with empathy and patience.")
    print("5. Respect her consent, privacy and dignity.")
    print("6. Respect her decision, including refusal.")

    print("\nAVAILABLE COMMANDS")
    print("-" * 70)

    print("/audio  - Select a fictional audio recording")
    print("/memory - View simulated memories")
    print("/stats  - View performance statistics")
    print("/help   - Display available commands")
    print("exit    - Finish the simulation")

    print("\nYou can also type a message directly.")

    print("\nUse fictional dialogue only.")
    print("Audio and dialogue are processed by external AI services.")

    print("\n" + "=" * 70)
    print("SIMULATION STARTED")
    print("=" * 70)

    print("\nMargaret is waiting for you to begin.")


# ============================================================
# Audio Input
# ============================================================


def select_audio() -> Path | None:

    root = tk.Tk()

    root.withdraw()

    root.attributes("-topmost", True)

    try:
        selected = filedialog.askopenfilename(
            title="Select fictional student audio",
            filetypes=[
                ("Supported audio", "*.wav *.mp3 *.webm"),
                ("WAV audio", "*.wav"),
                ("MP3 audio", "*.mp3"),
                ("WebM audio", "*.webm"),
            ],
        )

    finally:
        root.destroy()

    if not selected:
        return None

    return Path(selected)


# ============================================================
# Audio Playback
# ============================================================


async def play_audio(audio_bytes: bytes) -> None:

    try:
        await asyncio.to_thread(
            winsound.PlaySound,
            audio_bytes,
            winsound.SND_MEMORY | winsound.SND_NODEFAULT,
        )

    except RuntimeError:
        print("\nAudio playback unavailable.")
        print("Margaret's text response remains available.")


# ============================================================
# Memory Diagnostics
# ============================================================


def display_memory(session) -> None:

    memory = session.memory_manager.memory

    print("\n" + "=" * 70)
    print("SIMULATED MEMORY")
    print("=" * 70)

    print("Current turn:", memory.current_turn)

    print("Current emotion:", memory.current_emotion)

    print("Consent status:", memory.consent_status)

    print("Stored memories:", len(memory.memories))

    if not memory.memories:
        print("\nNo memories currently stored.")
        return

    for index, record in enumerate(
        memory.memories,
        start=1,
    ):
        print(f"\nMemory {index}")

        print("Type:", record.memory_type.value)

        print("Value:", record.value)

        print("Strength:", record.recall_strength)

        print("Protected:", record.protected)

        print("Recall count:", record.recall_count)

        print(
            "Reinforcement count:",
            record.reinforcement_count,
        )


# ============================================================
# Educational Feedback
# ============================================================


def display_feedback(feedback) -> None:

    if feedback is None:
        return

    print("\n" + "=" * 70)
    print("EDUCATIONAL COMMUNICATION FEEDBACK")
    print("=" * 70)

    print("\nGeneration source:", feedback.source.value)

    print("Conversation turns:", feedback.total_turns)

    print("Evaluated turns:", feedback.evaluated_turns)

    report = feedback.report

    if report is None:
        print("\nNo assessment report is available.")
        return

    print("\nOVERALL SUMMARY")
    print("-" * 70)

    print(report.summary)

    print("\nCOMPETENCY ASSESSMENT")
    print("-" * 70)

    for assessment in report.assessments:
        category = assessment.category.value

        rating = assessment.rating.value

        print(f"\n{category.replace('_', ' ').title()}")

        print(
            "Rating:",
            rating.replace("_", " ").title(),
        )

        print("Observation:", assessment.observation)

        if assessment.evidence_turns:
            print(
                "Evidence turns:",
                assessment.evidence_turns,
            )

    if report.strengths:
        print("\nWHAT YOU DID WELL")
        print("-" * 70)

        for index, strength in enumerate(
            report.strengths,
            start=1,
        ):
            print(f"{index}. {strength}")

    if report.improvements:
        print("\nAREAS FOR IMPROVEMENT")
        print("-" * 70)

        for index, improvement in enumerate(
            report.improvements,
            start=1,
        ):
            print(f"{index}. {improvement}")

    suggestion = report.suggested_response

    if suggestion is not None:
        print("\nSUGGESTED RESPONSE")
        print("-" * 70)

        print("Turn:", suggestion.turn_number)

        print("Try saying:", suggestion.suggested_message)

        print("Why:", suggestion.explanation)

    print("\n" + "=" * 70)


# ============================================================
# Performance Statistics
# ============================================================


def display_statistics(
    stats: dict,
    start_time: float,
) -> None:

    print("\n" + "=" * 70)
    print("SESSION STATISTICS")
    print("=" * 70)

    print("Conversation turns:", stats["turns"])

    print("Audio conversations:", stats["audio_turns"])

    print("Text conversations:", stats["text_turns"])

    print("Generated voice responses:", stats["voice_responses"])

    print("Text-only fallbacks:", stats["fallbacks"])

    print("System responses:", stats["system_responses"])

    print("Failed requests:", stats["failures"])

    print("Reported persona tokens:", stats["tokens"])

    print(
        "Session duration:",
        round(time.perf_counter() - start_time, 2),
        "seconds",
    )

    if stats["turns"]:
        print(
            "Average conversation latency:",
            round(
                stats["total_latency"] / stats["turns"],
                3,
            ),
            "seconds",
        )

        print(
            "Average simulation latency:",
            round(
                stats["simulation_latency"] / stats["turns"],
                3,
            ),
            "seconds",
        )

        print(
            "Average TTS latency:",
            round(
                stats["tts_latency"] / stats["turns"],
                3,
            ),
            "seconds",
        )

    if stats["audio_turns"]:
        print(
            "Average STT latency:",
            round(
                stats["stt_latency"] / stats["audio_turns"],
                3,
            ),
            "seconds",
        )

    print("=" * 70)


# ============================================================
# Main Simulation
# ============================================================


async def main() -> None:

    manager = ConfigurationManager()

    async with AsyncExitStack() as stack:
        llm = LLMService(manager)

        stack.push_async_callback(llm.close)

        stt = SpeechToTextService(manager)

        stack.push_async_callback(stt.close)

        tts = TextToSpeechService(manager)

        stack.push_async_callback(tts.close)

        sessions = SessionManager(manager)

        stack.callback(sessions.close_all_sessions)

        persona = PersonaEngine(
            manager=manager,
            llm_service=llm,
        )

        safety = SafetyEngine(
            manager=manager,
            llm_service=llm,
        )

        conversation = ConversationPipeline(
            manager=manager,
            persona_engine=persona,
            session_manager=sessions,
        )

        simulation = SimulationPipeline(
            manager=manager,
            conversation_pipeline=conversation,
            safety_engine=safety,
            session_manager=sessions,
        )

        pipeline = VoiceConversationPipeline(
            manager=manager,
            simulation_pipeline=simulation,
            stt_service=stt,
            tts_service=tts,
        )

        session = sessions.create_session(seed=1)

        stats = {
            "turns": 0,
            "audio_turns": 0,
            "text_turns": 0,
            "voice_responses": 0,
            "fallbacks": 0,
            "system_responses": 0,
            "failures": 0,
            "tokens": 0,
            "total_latency": 0.0,
            "simulation_latency": 0.0,
            "stt_latency": 0.0,
            "tts_latency": 0.0,
        }

        start_time = time.perf_counter()

        print_briefing()

        try:
            while True:
                message = input("\nStudent: ").strip()

                if not message:
                    continue

                command = message.lower()

                if command == "/stats":
                    display_statistics(stats, start_time)
                    continue

                if command == "/memory":
                    display_memory(session)
                    continue

                if command == "/help":
                    print("\n/audio  - Select audio")
                    print("/memory - View memory")
                    print("/stats  - View statistics")
                    print("exit    - Complete simulation")

                    continue

                try:
                    if command == "/audio":
                        path = select_audio()

                        if path is None:
                            print("Audio selection cancelled.")
                            continue

                        max_bytes = stt.validator.max_size_bytes

                        with path.open("rb") as audio_file:
                            audio_bytes = audio_file.read(max_bytes + 1)

                        print("\nProcessing student audio...")

                        result = await pipeline.process_audio(
                            session_id=session.session_id,
                            audio_bytes=audio_bytes,
                            filename=path.name,
                        )

                    else:
                        if command in {
                            "exit",
                            "quit",
                            "stop",
                        }:
                            print("\nCompleting simulation...")

                        else:
                            print("\nMargaret is thinking...")

                        result = await pipeline.process_text(
                            session_id=session.session_id,
                            student_message=message,
                        )

                    simulation_result = result.simulation

                    # ============================================
                    # System Interventions
                    # ============================================

                    if result.is_system_response:
                        stats["system_responses"] += 1

                        print("\n" + "=" * 70)
                        print("SYSTEM MESSAGE")
                        print("=" * 70)

                        print(result.response_text)

                        print(
                            "\nStatus:",
                            simulation_result.status.value,
                        )

                        print(
                            "Trainer required:",
                            result.requires_trainer,
                        )

                        if simulation_result.status == SimulationStatus.TERMINATED:
                            display_feedback(simulation_result.feedback)

                            break

                        if simulation_result.status == SimulationStatus.PAUSED:
                            print("\nSimulation paused.")
                            print("This demonstration will now close.")

                            break

                        continue

                    # ============================================
                    # Student Transcription
                    # ============================================

                    if result.transcription is not None:
                        print("\nRecognised student speech:")

                        print(result.transcription.text)

                        stats["audio_turns"] += 1

                    else:
                        stats["text_turns"] += 1

                    # ============================================
                    # Margaret's Response
                    # ============================================

                    print("\nMargaret:")

                    print(result.response_text)

                    persona_result = simulation_result.persona_result

                    response = persona_result.response

                    stats["turns"] += 1

                    stats["tokens"] += persona_result.token_usage.total_tokens or 0

                    stats["total_latency"] += result.total_latency_seconds

                    stats["simulation_latency"] += result.simulation_latency_seconds

                    stats["stt_latency"] += result.stt_latency_seconds

                    stats["tts_latency"] += result.tts_latency_seconds

                    # ============================================
                    # Audio Playback
                    # ============================================

                    if result.has_audio:
                        stats["voice_responses"] += 1

                        print("\nPlaying Margaret's voice...")

                        await play_audio(result.audio_bytes)

                    elif result.is_fallback:
                        stats["fallbacks"] += 1

                        print("\nText-only response.")

                        print(
                            "Fallback reason:",
                            result.speech.fallback_reason.value,
                        )

                    # ============================================
                    # Internal Diagnostics
                    # ============================================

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
                        "Concerns:",
                        [item.value for item in response.expressed_concerns],
                    )

                    print(
                        "Stored memories:",
                        len(session.memory_manager.memory.memories),
                    )

                    print(
                        "Conversation turns:",
                        session.memory_manager.memory.current_turn,
                    )

                    print("\n--- Performance Metrics ---")

                    print(
                        "STT latency:",
                        result.stt_latency_seconds,
                        "seconds",
                    )

                    print(
                        "Simulation latency:",
                        result.simulation_latency_seconds,
                        "seconds",
                    )

                    print(
                        "TTS latency:",
                        result.tts_latency_seconds,
                        "seconds",
                    )

                    print(
                        "Total latency:",
                        result.total_latency_seconds,
                        "seconds",
                    )

                    print(
                        "Persona tokens:",
                        persona_result.token_usage.total_tokens,
                    )

                    print("-" * 70)

                except SimAlError as error:
                    stats["failures"] += 1

                    print("\nApplication error:", error)

                    if not session.is_active or session.is_paused:
                        break

                except OSError:
                    stats["failures"] += 1

                    print("\nUnable to process the selected file.")

        except (KeyboardInterrupt, EOFError):
            print("\nDemonstration interrupted.")

        finally:
            display_statistics(
                stats=stats,
                start_time=start_time,
            )

    print("\nApplication closed.")


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nApplication interrupted by user.")
