import time
from uuid import UUID

from simal.config.configuration import ConfigurationManager
from simal.entity.simulation_entity import SimulationResult
from simal.entity.speech_entity import TranscriptionResult
from simal.entity.tts_entity import SpeechGenerationResult
from simal.entity.voice_entity import (
    VoiceConversationResult,
    VoiceInputType,
)
from simal.exception import SessionError, TextToSpeechError
from simal.pipeline.simulation_pipeline import SimulationPipeline
from simal.services.stt_service import SpeechToTextService
from simal.services.tts_service import TextToSpeechService


class VoiceConversationPipeline:
    """Coordinate speech recognition, simulation and speech generation."""

    def __init__(
        self,
        manager: ConfigurationManager,
        simulation_pipeline: SimulationPipeline,
        stt_service: SpeechToTextService,
        tts_service: TextToSpeechService,
    ) -> None:

        self.manager = manager

        self.logger = manager.logger

        self.simulation_pipeline = simulation_pipeline

        self.session_manager = simulation_pipeline.session_manager

        self.stt_service = stt_service

        self.tts_service = tts_service

        self.logger.info("Voice conversation pipeline initialized")

    # ========================================================
    # Session Validation
    # ========================================================

    def _validate_session(
        self,
        session_id: UUID,
    ) -> None:
        """Ensure the session is available for conversation."""

        session = self.session_manager.get_session(session_id)

        if not session.is_active:
            raise SessionError("Session is no longer active")

        if session.is_paused:
            raise SessionError("Session is paused")

    # ========================================================
    # Speech Generation
    # ========================================================

    async def _generate_margaret_speech(
        self,
        simulation: SimulationResult,
    ) -> SpeechGenerationResult:
        """Generate audio exclusively for Margaret's responses."""

        if not simulation.is_margaret_response:
            raise TextToSpeechError("System responses cannot use Margaret's voice")

        if simulation.persona_result is None:
            raise TextToSpeechError("Margaret response requires a persona result")

        response = simulation.persona_result.response

        speech = await self.tts_service.generate_speech(
            text=simulation.response_text,
            emotion=response.emotion,
            voice_style=response.voice_style,
        )

        return speech

    # ========================================================
    # Unified Response Construction
    # ========================================================

    async def _build_result(
        self,
        simulation: SimulationResult,
        input_type: VoiceInputType,
        transcription: TranscriptionResult | None,
        start_time: float,
    ) -> VoiceConversationResult:
        """Build the final result while preserving safety decisions."""

        # System interventions bypass Margaret's voice.

        if not simulation.is_margaret_response:
            latency = time.perf_counter() - start_time

            self.logger.info(
                "Voice pipeline system response | status=%s | latency=%.3fs",
                simulation.status.value,
                latency,
            )

            return VoiceConversationResult(
                input_type=input_type,
                simulation=simulation,
                transcription=None,
                speech=None,
                total_latency_seconds=round(latency, 3),
            )

        # Verify availability before requesting speech.

        self._validate_session(simulation.session_id)

        session = self.session_manager.get_session(simulation.session_id)

        if session.pending_check_in:
            raise SessionError("Safety confirmation is pending")

        turn_number = session.memory_manager.memory.current_turn

        speech = await self._generate_margaret_speech(
            simulation=simulation,
        )

        # Prevent delivery of stale audio after interruption.

        self._validate_session(simulation.session_id)

        current_session = self.session_manager.get_session(simulation.session_id)

        if current_session.pending_check_in:
            raise SessionError(
                "Safety confirmation became pending during speech generation"
            )

        if current_session.memory_manager.memory.current_turn != turn_number:
            raise SessionError("A newer conversation turn superseded this response")

        latency = time.perf_counter() - start_time

        result = VoiceConversationResult(
            input_type=input_type,
            simulation=simulation,
            transcription=transcription,
            speech=speech,
            total_latency_seconds=round(latency, 3),
        )

        self.logger.info(
            "Voice conversation completed | "
            "input=%s | audio=%s | fallback=%s | "
            "stt=%.3fs | simulation=%.3fs | "
            "tts=%.3fs | total=%.3fs",
            result.input_type.value,
            result.has_audio,
            result.is_fallback,
            result.stt_latency_seconds,
            result.simulation_latency_seconds,
            result.tts_latency_seconds,
            result.total_latency_seconds,
        )

        return result

    # ========================================================
    # Audio Conversation
    # ========================================================

    async def process_audio(
        self,
        session_id: UUID,
        audio_bytes: bytes,
        filename: str,
    ) -> VoiceConversationResult:
        """Process a fictional student audio recording."""

        start_time = time.perf_counter()

        self._validate_session(session_id)

        # Speech recognition validates audio before API calls.

        transcription = await self.stt_service.transcribe(
            audio_bytes=audio_bytes,
            filename=filename,
        )

        # The session may have been interrupted during recognition.

        self._validate_session(session_id)

        # All recognised speech goes through safety evaluation.

        simulation = await self.simulation_pipeline.process_message(
            session_id=session_id,
            student_message=transcription.text,
        )

        return await self._build_result(
            simulation=simulation,
            input_type=VoiceInputType.AUDIO,
            transcription=transcription,
            start_time=start_time,
        )

    # ========================================================
    # Text Conversation
    # ========================================================

    async def process_text(
        self,
        session_id: UUID,
        student_message: str,
    ) -> VoiceConversationResult:
        """Process typed student dialogue and generate speech."""

        start_time = time.perf_counter()

        self._validate_session(session_id)

        simulation = await self.simulation_pipeline.process_message(
            session_id=session_id,
            student_message=student_message,
        )

        return await self._build_result(
            simulation=simulation,
            input_type=VoiceInputType.TEXT,
            transcription=None,
            start_time=start_time,
        )
