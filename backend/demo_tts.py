import asyncio
import time
import winsound

from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import Emotion, VoiceStyle
from simal.exception import TextToSpeechError
from simal.services.tts_service import TextToSpeechService

# ============================================================
# Fictional Demonstration Scenarios
# ============================================================


SCENARIOS = {
    "1": {
        "emotion": "calm",
        "voice_style": "natural",
        "text": (
            "Good morning, Alex. "
            "I'm quite well, thank you. "
            "I'm just enjoying my morning tea."
        ),
    },
    "2": {
        "emotion": "worried",
        "voice_style": "uncertain",
        "text": (
            "Oh, a shower? "
            "I'm not entirely sure, dear. "
            "That bathroom floor can be terribly slippery."
        ),
    },
    "3": {
        "emotion": "annoyed",
        "voice_style": "defensive",
        "text": (
            "Now, there's no need to rush me. "
            "I can make my own decisions, thank you. "
            "I don't want a shower right now."
        ),
    },
    "4": {
        "emotion": "embarrassed",
        "voice_style": "soft",
        "text": (
            "Well, it's a little embarrassing, really. "
            "I'd rather nobody walked in while "
            "I was having my shower."
        ),
    },
    "5": {
        "emotion": "hopeful",
        "voice_style": "warm",
        "text": (
            "Oh, a warm towel would be lovely. "
            "That's very thoughtful of you, Alex. "
            "Perhaps we could talk about it after breakfast."
        ),
    },
}


# ============================================================
# Display Functions
# ============================================================


def print_header() -> None:
    """Display the demonstration introduction."""

    print("\n" + "=" * 70)
    print("SimAI - Margaret Voice Playground")
    print("=" * 70)

    print("\nCharacter: Margaret Wilson")
    print("Age: 82")
    print("Voice: Gacrux")
    print("Gender: Female")
    print("Provider: Google Gemini")

    print("\nUse fictional dialogue only.")
    print("Dialogue is sent to Gemini for speech generation.")
    print("Generated audio is processed in memory.")


def print_menu() -> None:
    """Display available emotional delivery options."""

    print("\n" + "-" * 70)
    print("AVAILABLE VOICE SCENARIOS")
    print("-" * 70)

    print("1. Calm        - Natural conversation")
    print("2. Worried     - Uncertain and hesitant")
    print("3. Annoyed     - Firm and defensive")
    print("4. Embarrassed - Soft and reserved")
    print("5. Hopeful     - Warm and appreciative")
    print("6. Custom fictional dialogue")

    print("\n/stats - Session statistics")
    print("/menu  - Display menu")
    print("exit   - End demonstration")


def print_statistics(
    latencies: list[float],
    total_duration: float,
    total_size_kb: float,
    fallback_count: int,
    failed_requests: int,
    session_start: float,
) -> None:
    """Display aggregate generation metrics."""

    print("\n" + "=" * 70)
    print("SESSION STATISTICS")
    print("=" * 70)

    total_requests = len(latencies) + fallback_count + failed_requests

    print("Total requests:", total_requests)

    print("Successful generations:", len(latencies))

    print("Text-only fallbacks:", fallback_count)

    print("Failed requests:", failed_requests)

    print(
        "Total generated audio:",
        round(total_duration, 3),
        "seconds",
    )

    print(
        "Total generated audio size:",
        round(total_size_kb, 2),
        "KB",
    )

    if total_requests:
        print(
            "Audio generation success rate:",
            round(
                len(latencies) / total_requests * 100,
                2,
            ),
            "%",
        )

    if latencies:
        print(
            "Average generation latency:",
            round(sum(latencies) / len(latencies), 3),
            "seconds",
        )

        print(
            "Minimum generation latency:",
            round(min(latencies), 3),
            "seconds",
        )

        print(
            "Maximum generation latency:",
            round(max(latencies), 3),
            "seconds",
        )

        if total_duration > 0:
            print(
                "Overall real-time factor:",
                round(sum(latencies) / total_duration, 4),
            )

    print(
        "Session duration:",
        round(time.perf_counter() - session_start, 2),
        "seconds",
    )

    print("=" * 70)


# ============================================================
# Custom Dialogue
# ============================================================


def get_custom_scenario() -> dict | None:
    """Collect fictional dialogue and an emotional style."""

    print("\nCUSTOM FICTIONAL DIALOGUE")

    text = input("Margaret's dialogue: ").strip()

    if not text:
        print("Dialogue cannot be empty.")
        return None

    if len(text) > 500:
        print("Dialogue must contain at most 500 characters.")
        return None

    print("\nChoose emotional delivery:")

    for key, scenario in SCENARIOS.items():
        print(f"{key}. {scenario['emotion'].capitalize()} ({scenario['voice_style']})")

    selection = input("\nSelect emotion: ").strip()

    if selection not in SCENARIOS:
        print("Invalid emotion selection.")
        return None

    selected = SCENARIOS[selection]

    return {
        "text": text,
        "emotion": selected["emotion"],
        "voice_style": selected["voice_style"],
    }


# ============================================================
# Main Demonstration
# ============================================================


async def main() -> None:
    """Run Margaret's interactive voice demonstration."""

    manager = ConfigurationManager()

    service = TextToSpeechService(manager)

    latencies: list[float] = []

    total_duration = 0.0
    total_size_kb = 0.0

    fallback_count = 0
    failed_requests = 0

    session_start = time.perf_counter()

    print_header()

    print("Model:", service.model)

    print_menu()

    try:
        while True:
            command = input("\nSelect scenario or command: ").strip().lower()

            if command in {"exit", "quit", "stop"}:
                print("\nEnding demonstration...")
                break

            if command == "/menu":
                print_menu()
                continue

            if command == "/stats":
                print_statistics(
                    latencies=latencies,
                    total_duration=total_duration,
                    total_size_kb=total_size_kb,
                    fallback_count=fallback_count,
                    failed_requests=failed_requests,
                    session_start=session_start,
                )

                continue

            if command == "6":
                scenario = get_custom_scenario()

                if scenario is None:
                    continue

            elif command in SCENARIOS:
                scenario = SCENARIOS[command]

            else:
                print("Invalid command. Type /menu for options.")
                continue

            text = scenario["text"]

            emotion = Emotion(scenario["emotion"])

            voice_style = VoiceStyle(scenario["voice_style"])

            print("\n" + "=" * 70)
            print("MARGARET")
            print("=" * 70)

            print("\nDialogue:")
            print(text)

            print("\nEmotion:", emotion.value)

            print("Voice style:", voice_style.value)

            print("Voice identity:", service.voice_id)

            print("\nGenerating speech...")

            try:
                result = await service.generate_speech(
                    text=text,
                    emotion=emotion,
                    voice_style=voice_style,
                )

                print("\n" + "-" * 70)
                print("GENERATION METRICS")
                print("-" * 70)

                print("Status:", result.status.value)

                print("Voice:", result.voice_id)

                print("Gender:", result.voice_gender)

                print(
                    "Latency:",
                    result.latency_seconds,
                    "seconds",
                )

                print("Attempts:", result.attempts)

                if result.is_fallback:
                    fallback_count += 1

                    print("\nTEXT-ONLY FALLBACK ACTIVATED")

                    print(
                        "Reason:",
                        result.fallback_reason.value,
                    )

                    print("\nMargaret:")
                    print(result.text)

                    print("\nOriginal dialogue preserved.")

                    continue

                latencies.append(result.latency_seconds)

                total_duration += result.duration_seconds or 0

                total_size_kb += result.audio_size_kb

                print(
                    "Audio duration:",
                    result.duration_seconds,
                    "seconds",
                )

                print(
                    "Audio size:",
                    result.audio_size_kb,
                    "KB",
                )

                print(
                    "Real-time factor:",
                    result.real_time_factor,
                )

                print("\nPlaying Margaret's voice...")

                try:
                    await asyncio.to_thread(
                        winsound.PlaySound,
                        result.audio_bytes,
                        winsound.SND_MEMORY | winsound.SND_NODEFAULT,
                    )

                    print("\nPLAYBACK SUCCESSFUL")

                except RuntimeError:
                    print("\nAudio playback failed.")
                    print("Margaret's dialogue remains available.")

                    print("\nMargaret:")
                    print(result.text)

            except TextToSpeechError as error:
                failed_requests += 1

                print("\nSpeech generation error:", error)

    except (KeyboardInterrupt, EOFError):
        print("\nDemonstration interrupted.")

    finally:
        close_task = asyncio.create_task(service.close())

        try:
            await asyncio.shield(close_task)

        except asyncio.CancelledError:
            await close_task
            raise

        print_statistics(
            latencies=latencies,
            total_duration=total_duration,
            total_size_kb=total_size_kb,
            fallback_count=fallback_count,
            failed_requests=failed_requests,
            session_start=session_start,
        )

        print("\nApplication closed.")


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nApplication interrupted by user.")
