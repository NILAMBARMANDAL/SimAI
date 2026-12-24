class SimAlError(Exception):
    """Base exception for the simAl application."""


class ConfigurationError(SimAlError):
    """Raised when application configuration is invalid."""


class LLMError(SimAlError):
    """Raised when the language model fails."""


class SpeechToTextError(SimAlError):
    """Raised when speech transcription fails."""

    def __init__(
        self, message: str, *, status: int | None = None, reason: str = "unknown"
    ):
        super().__init__(message)
        self.provider_status = status
        self.reason = reason


class TextToSpeechError(SimAlError):
    """Raised when speech generation fails."""


class SessionError(SimAlError):
    """Raised when session management fails."""


class MemoryErrorSimAl(SimAlError):
    """Raised when conversation memory operations fail."""


class SafetyError(SimAlError):
    """Raised when safety evaluation fails."""


class FeedbackError(SimAlError):
    """Raised when feedback generation fails."""


class AudioValidationError(SimAlError):
    """Raised when uploaded audio is invalid."""


class PersonaError(SimAlError):
    """Raised when persona response generation fails."""
