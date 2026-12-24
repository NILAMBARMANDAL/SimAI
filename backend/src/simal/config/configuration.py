from pathlib import Path

from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from simal.entity.config_entity import (
    ApplicationConfig,
    SimulationParams,
)
from simal.exception import ConfigurationError
from simal.logger import setup_logger
from simal.utils.common import create_directories, read_yaml

# ============================================================
# Environment Settings
# ============================================================


class EnvironmentSettings(BaseSettings):
    """Load environment variables and protect sensitive values."""

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_ignore_empty=True,
    )

    app_env: str = "development"
    frontend_origins: str = ""
    demo_access_code: SecretStr | None = None
    tts_development_mode: bool | None = None

    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    tts_api_key: SecretStr | None = None
    tts_voice_id: str | None = None


# ============================================================
# Configuration Manager
# ============================================================


class ConfigurationManager:
    """Centralized configuration management for SimAI."""

    def __init__(
        self,
        project_root: str | Path | None = None,
    ) -> None:

        self.project_root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[3]
        )

        self.config_path = self.project_root / "config" / "config.yaml"

        self.params_path = self.project_root / "config" / "params.yaml"

        self.env_path = self.project_root / ".env"

        self.config = self._load_application_config()

        self.params = self._load_simulation_params()

        self.settings = self._load_environment_settings()

        self.log_dir = self.project_root / self.config.logging.log_dir

        create_directories([self.log_dir])

        self.logger = setup_logger(
            name="simal",
            log_dir=self.log_dir,
            level=self.config.logging.level,
            max_bytes=self.config.logging.max_bytes,
            backup_count=self.config.logging.backup_count,
        )

        self.logger.info("Configuration initialized successfully")

    # ========================================================
    # Application Configuration
    # ========================================================

    def _load_application_config(
        self,
    ) -> ApplicationConfig:

        try:
            config_data = read_yaml(self.config_path)

            return ApplicationConfig.model_validate(config_data)

        except ValidationError as error:
            raise ConfigurationError("Invalid application configuration") from error

    # ========================================================
    # Simulation Parameters
    # ========================================================

    def _load_simulation_params(
        self,
    ) -> SimulationParams:

        try:
            params_data = read_yaml(self.params_path)

            return SimulationParams.model_validate(params_data)

        except ValidationError as error:
            raise ConfigurationError("Invalid simulation parameters") from error

    # ========================================================
    # Environment Variables
    # ========================================================

    def _load_environment_settings(
        self,
    ) -> EnvironmentSettings:

        try:
            return EnvironmentSettings(_env_file=self.env_path)

        except (ValidationError, OSError) as error:
            raise ConfigurationError("Unable to load environment settings") from error

    # ========================================================
    # API Key Validation
    # ========================================================

    def validate_api_keys(
        self,
        require_llm: bool = False,
        require_stt: bool = False,
        require_tts: bool = False,
    ) -> None:
        """Validate credentials required by selected services."""

        missing_keys = []

        if require_llm and not self.settings.gemini_api_key:
            missing_keys.append("GEMINI_API_KEY")

        if require_stt and not self.settings.groq_api_key:
            missing_keys.append("GROQ_API_KEY")

        if require_tts and not self.settings.tts_api_key:
            missing_keys.append("TTS_API_KEY")

        if missing_keys:
            raise ConfigurationError(
                "Missing required API keys: " + ", ".join(missing_keys)
            )

    # ========================================================
    # Voice Configuration
    # ========================================================

    def get_voice_id(self) -> str:
        """Return the configured Margaret voice identifier."""

        yaml_voice_id = self.config.text_to_speech.voice_id

        env_voice_id = self.settings.tts_voice_id

        if yaml_voice_id and env_voice_id and yaml_voice_id != env_voice_id:
            raise ConfigurationError("Conflicting TTS voice identifiers")

        voice_id = env_voice_id or yaml_voice_id

        if not voice_id or not voice_id.strip():
            raise ConfigurationError("Margaret's voice ID is not configured")

        return voice_id.strip()

    # ========================================================
    # Configuration Summary
    # ========================================================

    def get_summary(self) -> dict:
        """Return a configuration summary without credentials."""

        return {
            "application": self.config.app.name,
            "version": self.config.app.version,
            "environment": self.settings.app_env,
            "character": self.params.character.name,
            "age": self.params.character.age,
            "llm_provider": self.config.llm.provider,
            "stt_provider": (self.config.speech_to_text.provider),
            "tts_provider": (self.config.text_to_speech.provider),
            "voice_gender": (self.config.text_to_speech.voice_gender),
            "safety_enabled": self.params.safety.enabled,
            "memory_turns": (self.params.memory.max_recent_turns),
            "session_storage": self.config.session.storage,
            "audio_storage": (self.config.privacy.store_audio),
            "transcript_storage": (self.config.privacy.persist_transcripts),
        }
