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
        timeout_seconds: float = 20.0,
    ) -> None:

        self.manager = manager

        self.logger = manager.logger

        self.config = manager.config.text_to_speech

        if timeout_seconds <= 0:
            raise ConfigurationError("TTS timeout must be positive")

        self.timeout_seconds = timeout_seconds

        self._validate_configuration()

        api_key = manager.settings.gemini_api_key

        if api_key is None or not api_key.get_secret_value().strip():
            raise ConfigurationError("Gemini API key is missing")

        self.model = self.MODEL

        self.voice_id = manager.get_voice_id()

        self.provider = self.REQUIRED_PROVIDER

        self.validator = AudioValidator(manager)

        self._closed = False

        self.client = genai.Client(
            api_key=api_key.get_secret_value(),
            http_options=types.HttpOptions(
                api_version="v1beta",
                timeout=int(self.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(
                    attempts=1,
                ),
            ),
        )

        self.logger.info(
            "TTS service initialized | provider=%s | model=%s | voice=%s",
            self.provider,
            self.model,
            self.voice_id,
        )

    # ========================================================
    # Configuration Validation
    # ========================================================

    def _validate_configuration(self) -> None:
        """Enforce Margaret's approved voice configuration."""

        if self.config.provider != self.REQUIRED_PROVIDER:
            raise ConfigurationError("Unsupported text-to-speech provider")

        if self.manager.get_voice_id() != self.REQUIRED_VOICE:
            raise ConfigurationError("Margaret requires the approved Gacrux voice")

        if self.config.voice_gender != "female":
            raise ConfigurationError("Margaret requires a female voice")

        if self.config.allow_voice_switching:
            raise ConfigurationError("Voice switching must remain disabled")

        if self.config.allow_system_voice_fallback:
            raise ConfigurationError("System voice fallback must remain disabled")

        if self.config.fallback_mode != "text_only":
            raise ConfigurationError("Only text-only fallback is permitted")

    # ========================================================
    # Input Validation
    # ========================================================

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
            attempts=1,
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

        except errors.APIError:
            return self._build_fallback(
                text=text,
                emotion=emotion,
                voice_style=voice_style,
                reason=SpeechFallbackReason.API_ERROR,
                start_time=start_time,
            )

        except Exception as error:
            self.logger.warning(
                "TTS provider request failed | error_type=%s",
                type(error).__name__,
            )

            return self._build_fallback(
                text=text,
                emotion=emotion,
                voice_style=voice_style,
                reason=SpeechFallbackReason.GENERATION_FAILED,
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
        """Release Gemini client resources."""

        if self._closed:
            return

        try:
            await self.client.aio.aclose()

        finally:
            self.client.close()

            self._closed = True

        self.logger.info("TTS service closed successfully")
