from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI

from simal.api.dependencies import ApplicationServices
from simal.components.persona_engine import PersonaEngine
from simal.components.safety_engine import SafetyEngine
from simal.components.session_manager import SessionManager
from simal.pipeline.conversation_pipeline import ConversationPipeline
from simal.pipeline.simulation_pipeline import SimulationPipeline
from simal.pipeline.voice_pipeline import VoiceConversationPipeline
from simal.services.llm_service import LLMService
from simal.services.stt_service import SpeechToTextService
from simal.services.tts_service import TextToSpeechService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and release simulation resources."""

    manager = app.state.manager

    logger = manager.logger

    if manager.settings.app_env == "production" and (
        not manager.settings.gemini_api_key or not manager.settings.groq_api_key
    ):
        logger.warning(
            "Waiting for provider credentials. Simulation endpoints disabled."
        )
        app.state.services = None
        yield
        return

    logger.info("Starting SimAI application services")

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

        voice = VoiceConversationPipeline(
            manager=manager,
            simulation_pipeline=simulation,
            stt_service=stt,
            tts_service=tts,
        )

        app.state.services = ApplicationServices(
            manager=manager,
            sessions=sessions,
            simulation=simulation,
            voice=voice,
        )

        logger.info("SimAI application services initialized")

        try:
            yield

        finally:
            app.state.services = None

            logger.info("Shutting down SimAI application services")

    logger.info("SimAI application shutdown completed")
