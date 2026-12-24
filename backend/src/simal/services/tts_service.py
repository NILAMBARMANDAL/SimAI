import asyncio
import base64
import binascii
import time

import httpx
from google import genai
from google.genai import errors, types

from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import Emotion, VoiceStyle
from simal.entity.tts_entity import (
    SpeechFallbackReason,
    SpeechGenerationResult,
    SpeechGenerationStatus,
)
from simal.exception import (
    AudioValidationError,
    ConfigurationError,
    TextToSpeechError,
)
from simal.prompts.voice_prompt import build_voice_prompt
from simal.utils.audio_utils import AudioValidator


class TextToSpeechService:
    """Generate Margaret's speech using Gemini TTS."""

    MODEL = "gemini-3.8-flash-tts"

    REQUIRED_VOICE = "Gacrux"

    REQUIRED_PROVIDER = "google"

    def __init__(
        self,
        manager: ConfigurationManager,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        """Initialize Margaret's speech generation service."""

        self.manager = manager
        self.logger = manager.logger
        self.config = manager.config.text_to_speech
        self.params = manager.params.tts

        self.provider = self.config.provider
        self.model = self.params.model
        self.voice_id = manager.get_voice_id()

        self.enabled = self.params.enabled
        self.development_mode = self.params.development_mode

        self.timeout_seconds = (
            self.params.timeout_seconds if timeout_seconds is None else timeout_seconds
        )

        self.cooldown_seconds = self.params.rate_limit_cooldown_seconds

        self._cooldown_until = 0.0
        self._closed = False
        self.client = None

        if self.provider != "google":
            raise ConfigurationError("Unsupported TTS provider")

        if self.voice_id != self.REQUIRED_VOICE:
            raise ConfigurationError("Invalid Margaret voice identity")

        if self.config.voice_gender != "female":
            raise ConfigurationError("Margaret requires a female voice")

        if self.config.allow_voice_switching:
            raise ConfigurationError("Voice switching is prohibited")

        if self.config.allow_system_voice_fallback:
            raise ConfigurationError("System voice fallback is prohibited")

        if self.config.fallback_mode != "text_only":
            raise ConfigurationError("Invalid TTS fallback mode")

        if not 0 < self.timeout_seconds <= 120:
            raise ConfigurationError("Invalid TTS timeout")

        self.validator = AudioValidator(manager)

        if self.enabled and not self.development_mode:
            api_key = manager.settings.gemini_api_key

            if not api_key or not api_key.get_secret_value().strip():
                raise ConfigurationError("Gemini API key is missing")

            self.client = genai.Client(
                api_key=api_key.get_secret_value(),
                http_options=types.HttpOptions(
                    api_version="v1beta",
                    timeout=max(1, int(self.timeout_seconds * 1000)),
                    retry_options=types.HttpRetryOptions(
                        attempts=1,
                    ),
                ),
            )

        self.logger.info(
            "TTS initialized | model=%s | voice=%s | enabled=%s | development=%s",
            self.model,
            self.voice_id,
            self.enabled,
            self.development_mode,
        )

    @property
    def cooldown_remaining(self) -> float:
        """Return remaining cooldown in seconds."""

        return max(
            0.0,
            self._cooldown_until - time.monotonic(),
        )

    @staticmethod
    def _is_rate_limit_error(error: Exception) -> bool:
        """Recognize provider rate-limit errors."""

        response = getattr(error, "response", None)

        codes = (
            getattr(error, "status_code", None),
            getattr(error, "code", None),
            getattr(response, "status_code", None),
        )

        return (
            any(str(code) == "429" for code in codes)
            or type(error).__name__ == "RateLimitError"
        )

    def _activate_cooldown(self, error: Exception) -> None:
        """Temporarily suspend speech generation requests."""

        delay = float(self.cooldown_seconds)

        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {}) or {}

        retry_after = headers.get("Retry-After")

        if retry_after is not None:
            try:
                value = float(retry_after)

                if 0 < value <= 86400:
                    delay = max(delay, value)

            except (TypeError, ValueError):
                pass

        self._cooldown_until = max(
            self._cooldown_until,
            time.monotonic() + delay,
        )

        self.logger.warning(
            "TTS rate limit reached | cooldown=%.1fs",
            delay,
        )

    @staticmethod
    def _validate_text(text: str) -> str:
        """Validate Margaret's dialogue before generation."""

        if not isinstance(text, str):
            raise TextToSpeechError("Speech text must be a string")

        text = text.strip()

        if not text:
            raise TextToSpeechError("Speech text cannot be empty")

        if len(text) > 500:
            raise TextToSpeechError("Speech text exceeds maximum length")

        return text

    # ========================================================
    # Audio Extraction
    # ========================================================

    def _extract_audio(self, response) -> bytes:
        """Extract and decode Gemini-generated audio."""

        output_audio = getattr(
            response,
            "output_audio",
            None,
        )

        if output_audio is None:
            return b""

        encoded_audio = getattr(
            output_audio,
            "data",
            None,
        )

        if not encoded_audio:
            return b""

        if not isinstance(encoded_audio, (str, bytes)):
            raise AudioValidationError("Unexpected generated audio representation")

        max_encoded_size = 4 * ((self.validator.max_size_bytes + 2) // 3)

        if len(encoded_audio) > max_encoded_size:
            raise AudioValidationError("Generated audio exceeds maximum size")

        try:
            return base64.b64decode(
                encoded_audio,
                validate=True,
            )

        except (binascii.Error, ValueError) as error:
            raise AudioValidationError(
                "Generated audio contains invalid base64 data"
            ) from error

    # ========================================================
    # Text-Only Fallback
    # ========================================================

    def _build_fallback(
        self,
        text: str,
        emotion: Emotion,
        voice_style: VoiceStyle,
        reason: SpeechFallbackReason,
        start_time: float,
    ) -> SpeechGenerationResult:
        """Preserve Margaret's dialogue when audio is unavailable."""

        latency = time.perf_counter() - start_time

        self.logger.warning(
            "TTS text-only fallback | reason=%s | latency=%.3fs",
            reason.value,
            latency,
        )

        return SpeechGenerationResult(
            text=text,
            provider=self.provider,
            model=self.model,
            voice_id=self.REQUIRED_VOICE,
            emotion=emotion,
            voice_style=voice_style,
            status=SpeechGenerationStatus.TEXT_ONLY,
            audio_bytes=None,
            audio_format=None,
            duration_seconds=None,
            latency_seconds=round(latency, 3),
            attempts=(
                0
                if reason
                in {
                    SpeechFallbackReason.DISABLED,
                    SpeechFallbackReason.DEVELOPMENT_MODE,
                    SpeechFallbackReason.COOLDOWN_ACTIVE,
                }
                else 1
            ),
            fallback_reason=reason,
        )

    # ========================================================
    # Gemini Speech Generation
    # ========================================================

    async def _request_speech(
        self,
        text: str,
        voice_prompt: str,
    ):
        """Request speech using Margaret's fixed voice."""

        return await self.client.aio.interactions.create(
            model=self.model,
            store=False,
            input=[
                {
                    "type": "user_input",
                    "content": [
                        {
                            "type": "text",
                            "text": text,
                            "annotations": [
                                {
                                    "type": "speech_metadata",
                                    "style": voice_prompt,
                                }
                            ],
                        }
                    ],
                }
            ],
            response_format={
                "type": "audio",
            },
            generation_config={
                "speech_config": [
                    {
                        "voice": self.REQUIRED_VOICE,
                    }
                ],
            },
        )

    # ========================================================
    # Main Speech Generation
    # ========================================================

    async def generate_speech(
        self,
        text: str,
        emotion: Emotion,
        voice_style: VoiceStyle,
    ) -> SpeechGenerationResult:
        """Generate validated emotional speech for Margaret."""

        if self._closed:
            raise TextToSpeechError("Text-to-speech service is closed")

        text = self._validate_text(text)

        if not isinstance(emotion, Emotion):
            raise TextToSpeechError("Invalid Margaret emotion")

        if not isinstance(voice_style, VoiceStyle):
            raise TextToSpeechError("Invalid Margaret voice style")

        start_time = time.perf_counter()

        skip_reason = None

        if not self.enabled:
            skip_reason = SpeechFallbackReason.DISABLED

        elif self.development_mode:
            skip_reason = SpeechFallbackReason.DEVELOPMENT_MODE

        elif self.cooldown_remaining > 0:
            skip_reason = SpeechFallbackReason.COOLDOWN_ACTIVE

        if skip_reason is not None:
            return self._build_fallback(
                text=text,
                emotion=emotion,
                voice_style=voice_style,
                reason=skip_reason,
                start_time=start_time,
            )

        voice_prompt = build_voice_prompt(
            emotion=emotion,
            voice_style=voice_style,
        )

        start_time = time.perf_counter()

        try:
            async with asyncio.timeout(self.timeout_seconds):
                response = await self._request_speech(
                    text=text,
                    voice_prompt=voice_prompt,
                )

        except (TimeoutError, httpx.TimeoutException):
            return self._build_fallback(
                text=text,
                emotion=emotion,
                voice_style=voice_style,
                reason=SpeechFallbackReason.TIMEOUT,
                start_time=start_time,
            )

        except httpx.TransportError:
            return self._build_fallback(
                text=text,
                emotion=emotion,
                voice_style=voice_style,
                reason=SpeechFallbackReason.NETWORK_ERROR,
                start_time=start_time,
            )

        except Exception as error:
            if self._is_rate_limit_error(error):
                self._activate_cooldown(error)
                reason = SpeechFallbackReason.RATE_LIMITED

            elif type(error).__name__ == "APITimeoutError":
                reason = SpeechFallbackReason.TIMEOUT

            elif type(error).__name__ == "APIConnectionError":
                reason = SpeechFallbackReason.NETWORK_ERROR

            elif isinstance(error, errors.APIError):
                reason = SpeechFallbackReason.API_ERROR

            else:
                reason = SpeechFallbackReason.GENERATION_FAILED

            self.logger.warning(
                "TTS provider request failed | error_type=%s",
                type(error).__name__,
            )

            return self._build_fallback(
                text=text,
                emotion=emotion,
                voice_style=voice_style,
                reason=reason,
                start_time=start_time,
            )

        try:
            audio_bytes = self._extract_audio(response)

            if not audio_bytes:
                return self._build_fallback(
                    text=text,
                    emotion=emotion,
                    voice_style=voice_style,
                    reason=SpeechFallbackReason.EMPTY_AUDIO,
                    start_time=start_time,
                )

            metadata = await asyncio.to_thread(
                self.validator.validate,
                audio_bytes=audio_bytes,
                filename="margaret.wav",
            )

        except AudioValidationError:
            return self._build_fallback(
                text=text,
                emotion=emotion,
                voice_style=voice_style,
                reason=SpeechFallbackReason.INVALID_AUDIO,
                start_time=start_time,
            )

        latency = time.perf_counter() - start_time

        result = SpeechGenerationResult(
            text=text,
            provider=self.provider,
            model=self.model,
            voice_id=self.REQUIRED_VOICE,
            emotion=emotion,
            voice_style=voice_style,
            status=SpeechGenerationStatus.SUCCESS,
            audio_bytes=audio_bytes,
            audio_format="wav",
            duration_seconds=metadata.duration_seconds,
            latency_seconds=round(latency, 3),
            attempts=1,
        )

        self.logger.info(
            "Speech generation completed | "
            "emotion=%s | style=%s | "
            "duration=%.3fs | latency=%.3fs | "
            "size=%.2fKB",
            emotion.value,
            voice_style.value,
            metadata.duration_seconds,
            latency,
            result.audio_size_kb,
        )

        return result

    # ========================================================
    # Resource Cleanup
    # ========================================================

    async def close(self) -> None:
        """Release speech generation resources."""

        if self._closed:
            return

        self._closed = True

        if self.client is not None:
            try:
                await self.client.aio.aclose()
            finally:
                self.client.close()

        self.logger.info("TTS service closed successfully")
