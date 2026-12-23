from pydantic import ValidationError

from simal.config.configuration import ConfigurationManager
from simal.entity.conversation_entity import MargaretResponse
from simal.entity.persona_entity import PersonaResult
from simal.exception import LLMError, PersonaError
from simal.prompts.persona_prompt import build_persona_prompt
from simal.services.llm_service import LLMService


class PersonaEngine:
    """Generate validated conversational responses for Margaret."""

    def __init__(
        self,
        manager: ConfigurationManager,
        llm_service: LLMService,
    ) -> None:

        self.manager = manager

        self.logger = manager.logger

        self.llm_service = llm_service

        self.params = manager.params

        self.system_prompt = build_persona_prompt(self.params)

        self.logger.info("Persona engine initialized successfully")

    # ========================================================
    # Response Validation
    # ========================================================

    @staticmethod
    def _validate_response(
        response_text: str,
    ) -> MargaretResponse:
        """Validate structured AI output."""

        try:
            return MargaretResponse.model_validate_json(response_text)

        except ValidationError as error:
            raise PersonaError("Invalid structured persona response") from error

    # ========================================================
    # Response Generation
    # ========================================================

    async def generate(
        self,
        student_message: str,
    ) -> PersonaResult:
        """Generate a structured Margaret response."""

        if not isinstance(student_message, str):
            raise PersonaError("Student message must be a string")

        student_message = student_message.strip()

        if not student_message:
            raise PersonaError("Student message cannot be empty")

        try:
            llm_response = await self.llm_service.generate_response(
                system_prompt=self.system_prompt,
                user_message=student_message,
                response_schema=MargaretResponse,
            )

        except LLMError as error:
            raise PersonaError("Unable to generate Margaret's response") from error

        validated_response = self._validate_response(llm_response.text)

        result = PersonaResult(
            response=validated_response,
            model=llm_response.model,
            latency_seconds=llm_response.latency_seconds,
            token_usage=llm_response.token_usage,
            attempts=llm_response.attempts,
        )

        self.logger.info(
            "Persona response validated | latency=%.3fs | tokens=%s",
            result.latency_seconds,
            result.token_usage.total_tokens,
        )

        return result

    # ========================================================
    # Character Information
    # ========================================================

    def get_character_info(self) -> dict:
        """Return basic fictional character information."""

        character = self.params.character

        return {
            "name": character.name,
            "age": character.age,
            "gender": character.gender,
            "language": character.language,
            "role": character.role,
            "memory_condition": character.memory_condition,
            "scenario": character.scenario,
            "initial_response": character.initial_response,
        }

    # ========================================================
    # Initial Response
    # ========================================================

    def get_initial_response(self) -> str:
        """Return Margaret's configured opening dialogue."""

        return self.params.character.initial_response.strip()
