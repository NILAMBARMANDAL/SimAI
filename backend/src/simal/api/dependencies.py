from dataclasses import dataclass

from fastapi import HTTPException, Request

from simal.components.session_manager import SessionManager
from simal.config.configuration import ConfigurationManager
from simal.pipeline.simulation_pipeline import SimulationPipeline
from simal.pipeline.voice_pipeline import VoiceConversationPipeline


@dataclass(frozen=True)
class ApplicationServices:
    """Shared application services."""

    manager: ConfigurationManager
    sessions: SessionManager
    simulation: SimulationPipeline
    voice: VoiceConversationPipeline


def get_services(request: Request) -> ApplicationServices:
    """Retrieve initialized application services."""

    services = getattr(request.app.state, "services", None)

    if services is None:
        raise HTTPException(
            status_code=503,
            detail="Simulation services are unavailable",
        )

    return services
