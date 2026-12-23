import asyncio
import time

import httpx
from google import genai
from google.genai import errors, types

from simal.config.configuration import ConfigurationManager
from simal.entity.llm_entity import LLMResponse, TokenUsage
from simal.exception import ConfigurationError, LLMError


class LLMService:
    """Asynchronous Gemini language model service."""

    def __init__(
        self,
        manager: ConfigurationManager,
    ) -> None:

        self.manager = manager

        self.logger = manager.logger

        self.config = manager.config.llm

        self.params = manager.params.llm

        manager.validate_api_keys(require_llm=True)

        if not self.config.model:
            raise ConfigurationError("LLM model is not configured")

        self.model = self.config.model

        api_key = manager.settings.gemini_api_key

        if api_key is None:
            raise ConfigurationError("Gemini API key is missing")

        self.client = genai.Client(
            api_key=api_key.get_secret_value(),
            http_options=types.HttpOptions(
                timeout=int(self.params.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

        self.logger.info(
            "LLM service initialized with model %s",
            self.model,
        )

    @staticmethod
    def _extract_token_usage(response) -> TokenUsage:
        """Extract token usage from the Gemini response."""

        usage = response.usage_metadata

        if usage is None:
            return TokenUsage()

        return TokenUsage(
            input_tokens=usage.prompt_token_count,
            output_tokens=usage.candidates_token_count,
            total_tokens=usage.total_token_count,
        )

    async def generate_response(
        self,
        system_prompt: str,
        user_message: str,
    ) -> LLMResponse:
        """Generate an asynchronous language model response."""

        if not system_prompt.strip():
            raise LLMError("System prompt cannot be empty")

        if not user_message.strip():
            raise LLMError("User message cannot be empty")

        start_time = time.perf_counter()

        max_attempts = self.params.max_retries + 1

        for attempt in range(1, max_attempts + 1):
            try:
                async with asyncio.timeout(self.params.timeout_seconds):
                    response = await self.client.aio.models.generate_content(
                        model=self.model,
                        contents=user_message,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=self.params.temperature,
                            max_output_tokens=(self.params.max_output_tokens),
                        ),
                    )

                text = response.text

                if not text or not text.strip():
                    raise LLMError("Gemini returned an empty response")

                latency = time.perf_counter() - start_time

                usage = self._extract_token_usage(response)

                result = LLMResponse(
                    text=text.strip(),
                    model=self.model,
                    latency_seconds=round(latency, 3),
                    token_usage=usage,
                    attempts=attempt,
                )

                self.logger.info(
                    "LLM request completed | latency=%.3fs | tokens=%s | attempts=%d",
                    latency,
                    usage.total_tokens,
                    attempt,
                )

                return result

            except errors.APIError as error:
                if error.code not in {
                    429,
                    500,
                    502,
                    503,
                    504,
                }:
                    raise LLMError(f"Gemini API error: {error.code}") from error

                self.logger.warning(
                    "Transient Gemini API failure | status=%s | attempt=%d",
                    error.code,
                    attempt,
                )

            except (TimeoutError, httpx.TransportError):
                self.logger.warning(
                    "LLM network failure or timeout | attempt=%d",
                    attempt,
                )

            if attempt < max_attempts:
                delay = 2 ** (attempt - 1)

                await asyncio.sleep(delay)

        raise LLMError(f"LLM request failed after {max_attempts} attempts")

    async def close(self) -> None:
        """Release Gemini client resources."""

        await self.client.aio.aclose()

        self.client.close()

        self.logger.info("LLM service closed successfully")
