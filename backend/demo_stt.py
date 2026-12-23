import asyncio
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

from simal.config.configuration import ConfigurationManager
from simal.exception import (
    AudioValidationError,
    SpeechToTextError,
)
from simal.services.stt_service import SpeechToTextService


def select_audio_file() -> Path | None:
    """Select a fictional audio recording."""

    root = tk.Tk()

    root.withdraw()

    root.attributes("-topmost", True)

    try:
        selected_file = filedialog.askopenfilename(
            title="Select fictional audio recording",
            filetypes=[
                ("Supported audio", "*.wav *.mp3 *.webm"),
                ("WAV audio", "*.wav"),
                ("MP3 audio", "*.mp3"),
                ("WebM audio", "*.webm"),
            ],
        )

    finally:
        root.destroy()

    if not selected_file:
        return None

    return Path(selected_file)


def print_header() -> None:
    """Display the demonstration instructions."""

    print("\n" + "=" * 70)
    print("SimAI - Speech Recognition Playground")
    print("=" * 70)

    print("\nSpeech recognition provider: Groq")
    print("Supported formats: WAV, MP3, WebM")

    print("\nINSTRUCTIONS")
    print("-" * 70)

    print("Use fictional audio recordings only.")
    print("Selected audio will be sent to Groq for transcription.")
    print("Audio and transcripts are not saved by this demo.")

    print("\nCOMMANDS")
    print("-" * 70)

    print("Enter  - Select an audio recording")
    print("/stats - View performance statistics")
    print("exit   - End the demonstration")


def print_statistics(
    latencies: list[float],
    total_duration: float,
    total_words: int,
    failed_requests: int,
    session_start: float,
) -> None:
    """Display aggregate speech recognition statistics."""

    print("\n" + "=" * 70)
    print("SESSION STATISTICS")
    print("=" * 70)

    print("Successful transcriptions:", len(latencies))

    print("Failed requests:", failed_requests)

    print(
        "Total audio duration:",
        round(total_duration, 3),
        "seconds",
    )

    print("Total recognised words:", total_words)

    print(
        "Session duration:",
        round(time.perf_counter() - session_start, 2),
        "seconds",
    )

    if latencies:
        print(
            "Average latency:",
            round(sum(latencies) / len(latencies), 3),
            "seconds",
        )

        print(
            "Minimum latency:",
            round(min(latencies), 3),
            "seconds",
        )

        print(
            "Maximum latency:",
            round(max(latencies), 3),
            "seconds",
        )

        if total_duration > 0:
            print(
                "Overall real-time factor:",
                round(sum(latencies) / total_duration, 4),
            )

    print("=" * 70)


async def main() -> None:
    """Run the interactive speech recognition demonstration."""

    manager = ConfigurationManager()

    service = SpeechToTextService(manager)

    latencies: list[float] = []

    total_duration = 0.0
    total_words = 0
    failed_requests = 0

    session_start = time.perf_counter()

    print_header()

    print("\nModel:", service.model)
    print("Language:", service.language)

    try:
        while True:
            command = (
                input("\nPress Enter to select audio or type a command: ")
                .strip()
                .lower()
            )

            if command in {"exit", "quit", "stop"}:
                print("\nEnding demonstration...")
                break

            if command == "/stats":
                print_statistics(
                    latencies=latencies,
                    total_duration=total_duration,
                    total_words=total_words,
                    failed_requests=failed_requests,
                    session_start=session_start,
                )

                continue

            if command:
                print("Unknown command.")
                continue

            audio_path = select_audio_file()

            if audio_path is None:
                print("\nAudio selection cancelled.")
                continue

            try:
                max_bytes = service.validator.max_size_bytes

                with audio_path.open("rb") as audio_file:
                    audio_bytes = audio_file.read(max_bytes + 1)

                print("\n" + "=" * 70)
                print("AUDIO INPUT")
                print("=" * 70)

                print(
                    "Format:",
                    audio_path.suffix.lower(),
                )

                print(
                    "Size:",
                    round(len(audio_bytes) / 1024, 2),
                    "KB",
                )

                print("\nValidating and transcribing audio...")

                result = await service.transcribe(
                    audio_bytes=audio_bytes,
                    filename=audio_path.name,
                )

                latencies.append(result.latency_seconds)

                total_duration += result.duration_seconds or 0

                total_words += result.word_count

                print("\n" + "=" * 70)
                print("RECOGNISED SPEECH")
                print("=" * 70)

                print("\nStudent:")
                print(result.text)

                print("\n" + "-" * 70)
                print("PERFORMANCE METRICS")
                print("-" * 70)

                print("Provider:", result.provider)
                print("Model:", result.model)
                print("Language:", result.language)

                print(
                    "Audio duration:",
                    result.duration_seconds,
                    "seconds",
                )

                print(
                    "Transcription latency:",
                    result.latency_seconds,
                    "seconds",
                )

                print("Word count:", result.word_count)

                print("Attempts:", result.attempts)

                print(
                    "Real-time factor:",
                    result.real_time_factor,
                )

                if result.duration_seconds and result.latency_seconds > 0:
                    speed = result.duration_seconds / result.latency_seconds

                    print(
                        "Processing speed:",
                        round(speed, 2),
                        "x real time",
                    )

                print("\nTRANSCRIPTION SUCCESSFUL")

                print("=" * 70)

            except AudioValidationError as error:
                failed_requests += 1

                print("\nAudio validation failed:", error)

            except SpeechToTextError as error:
                failed_requests += 1

                print("\nSpeech recognition failed:", error)

            except OSError:
                failed_requests += 1

                print("\nUnable to read the selected audio file.")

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
            total_words=total_words,
            failed_requests=failed_requests,
            session_start=session_start,
        )

        print("\nApplication closed.")


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nApplication interrupted by user.")
