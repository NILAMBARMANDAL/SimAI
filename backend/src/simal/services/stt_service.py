import asyncio
import time

from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AsyncGroq,
)
from pydantic import ValidationError

from simal.config.configuration import ConfigurationManager
from simal.entity.speech_entity import TranscriptionResult
from simal.exception import ConfigurationError, SpeechToTextError
from simal.utils.audio_utils import AudioMetadata, AudioValidator


class SpeechToTextService:
    """Asynchronous Groq Whisper speech recognition service."""

    RETRYABLE_STATUS_CODES = {
        408,
        429,
        500,
        502,
        503,
        504,
    }

    def __init__(
        self,
        manager: ConfigurationManager,
        *,
        timeout_seconds: float = 15.0,
        max_retries: int = 1,
    ) -> None:

        self.manager = manager

        self.logger = manager.logger

        self.config = manager.config.speech_to_text

        if timeout_seconds <= 0:
            raise ConfigurationError("STT timeout must be positive")

        if max_retries < 0:
            raise ConfigurationError("STT retries cannot be negative")

        self.timeout_seconds = timeout_seconds

        self.max_retries = max_retries

        if self.config.provider != "groq":
            raise ConfigurationError("Unsupported speech-to-text provider")

        if not self.config.model:
            raise ConfigurationError("Speech recognition model is not configured")

        api_key = manager.settings.groq_api_key

        if api_key is None or not api_key.get_secret_value().strip():
            raise ConfigurationError("Groq API key is missing")

        self.provider = self.config.provider

        self.model = self.config.model

        self.language = self.config.language

        self.validator = AudioValidator(manager)

        # Accept accidental surrounding whitespace or a pasted dotenv assignment.
        key = api_key.get_secret_value().strip().removeprefix("GROQ_API_KEY=").strip()
        if len(key) >= 2 and key[0] == key[-1] and key[0] in ("'", '"'):
            key = key[1:-1].strip()
        self.client = AsyncGroq(
            api_key=key,
            timeout=self.timeout_seconds,
            max_retries=0,
        )

        self._closed = False

        self.logger.info(
            "STT service initialized | provider=%s | model=%s | language=%s",
            self.provider,
            self.model,
            self.language,
        )

    # ========================================================
    # Audio Validation
    # ========================================================

    async def _validate_audio(
        self,
        audio_bytes: bytes,
        filename: str,
    ) -> AudioMetadata:
        """Validate audio without blocking the event loop."""

        return await asyncio.to_thread(
            self.validator.validate,
            audio_bytes=audio_bytes,
            filename=filename,
        )

    # ========================================================
    # Result Construction
    # ========================================================

    def _build_result(
        self,
        response,
        metadata: AudioMetadata,
        latency: float,
        attempt: int,
    ) -> TranscriptionResult:
        """Convert the Groq response into a validated result."""

        text = getattr(response, "text", None)

        if not isinstance(text, str) or not text.strip():
            raise SpeechToTextError(
                "No speech was recognised in the audio", reason="empty"
            )

        text = text.strip()

        if len(text) > 2000:
            raise SpeechToTextError("Transcription exceeds maximum message length")

        detected_language = getattr(
            response,
            "language",
            None,
        )

        try:
            return TranscriptionResult(
                text=text,
                provider=self.provider,
                model=self.model,
                language=detected_language or self.language,
                duration_seconds=metadata.duration_seconds,
                latency_seconds=round(latency, 3),
                attempts=attempt,
            )

        except ValidationError:
            raise SpeechToTextError("Invalid speech recognition response") from None

    # ========================================================
    # Speech Recognition
    # ========================================================

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str,
    ) -> TranscriptionResult:
        """Validate and transcribe an audio recording."""

        if self._closed:
            raise SpeechToTextError("Speech recognition service is closed")

        start_time = time.perf_counter()

        metadata = await self._validate_audio(
            audio_bytes=audio_bytes,
            filename=filename,
        )

        max_attempts = self.max_retries + 1

        # Avoid forwarding the user's original filename.

        upload_filename = f"audio.{metadata.audio_format}"

        status = None
        reason = "unknown"
        for attempt in range(1, max_attempts + 1):
            try:
                async with asyncio.timeout(self.timeout_seconds):
                    response = await self.client.audio.transcriptions.create(
                        file=(
                            upload_filename,
                            audio_bytes,
                        ),
                        model=self.model,
                        language=self.language,
                        response_format="verbose_json",
                        temperature=0.0,
                    )

                latency = time.perf_counter() - start_time

                result = self._build_result(
                    response=response,
                    metadata=metadata,
                    latency=latency,
                    attempt=attempt,
                )

                self.logger.info(
                    "Speech transcription completed | "
                    "duration=%.3fs | latency=%.3fs | "
                    "words=%d | attempts=%d",
                    metadata.duration_seconds,
                    result.latency_seconds,
                    result.word_count,
                    result.attempts,
                )

                return result

            except APIStatusError as error:
                status = error.status_code
                reason = "provider"
                self.logger.warning(
                    "STT request rejected | status=%d | attempt=%d", status, attempt
                )
                if error.status_code not in self.RETRYABLE_STATUS_CODES:
                    raise SpeechToTextError(
                        f"Groq API error: {status}", status=status, reason=reason
                    ) from None

                self.logger.warning(
                    "Transient Groq API failure | status=%d | attempt=%d",
                    error.status_code,
                    attempt,
                )

            except (
                TimeoutError,
                APIConnectionError,
            ) as exc:
                status = None
                reason = "timeout" if isinstance(exc, TimeoutError) else "connection"
                self.logger.warning(
                    "STT connection failure or timeout | attempt=%d",
                    attempt,
                )

            except APIError:
                raise SpeechToTextError("Speech recognition API failure") from None

            if attempt < max_attempts:
                delay = min(
                    2 ** (attempt - 1),
                    8,
                )

                self.logger.info(
                    "Retrying speech recognition in %d seconds",
                    delay,
                )

                await asyncio.sleep(delay)

        raise SpeechToTextError(
            f"Speech recognition failed after {max_attempts} attempts",
            status=status,
            reason=reason,
        )

    # ========================================================
    # Resource Cleanup
    # ========================================================

    async def close(self) -> None:
        """Release Groq client resources."""

        if self._closed:
            return

        await self.client.close()

        self._closed = True

        self.logger.info("STT service closed successfully")
