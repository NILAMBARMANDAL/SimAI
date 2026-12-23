from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

# ============================================================
# Base Configuration
# ============================================================


class BaseConfig(BaseModel):
    """Base model for application configuration."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        str_min_length=1,
        allow_inf_nan=False,
    )


# ============================================================
# Application Configuration
# ============================================================


class AppConfig(BaseConfig):
    name: str
    version: str
    environment: Literal[
        "development",
        "testing",
        "production",
    ]
    debug: bool


class ServerConfig(BaseConfig):
    host: str
    port: int = Field(ge=1, le=65535)


class FrontendConfig(BaseConfig):
    allowed_origins: list[str] = Field(min_length=1)


class LoggingConfig(BaseConfig):
    level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ]

    log_dir: str
    max_bytes: PositiveInt
    backup_count: NonNegativeInt


# ============================================================
# AI Service Configuration
# ============================================================


class LLMConfig(BaseConfig):
    provider: Literal["google"]
    model: str | None


class SpeechToTextConfig(BaseConfig):
    provider: Literal["groq"]
    model: str | None
    language: str


class TextToSpeechConfig(BaseConfig):
    provider: str | None
    voice_id: str | None

    voice_gender: Literal["female"]

    allow_voice_switching: Literal[False]
    allow_system_voice_fallback: Literal[False]

    fallback_mode: Literal["text_only"]


# ============================================================
# Session Configuration
# ============================================================


class SessionConfig(BaseConfig):
    storage: Literal["memory"]
    timeout_minutes: PositiveInt
    max_sessions: PositiveInt


# ============================================================
# Audio Configuration
# ============================================================


class AudioConfig(BaseConfig):
    max_duration_seconds: PositiveInt
    max_file_size_mb: PositiveInt

    allowed_formats: list[Literal["wav", "mp3", "webm"]] = Field(min_length=1)


# ============================================================
# Privacy Configuration
# ============================================================


class PrivacyConfig(BaseConfig):
    store_audio: Literal[False]
    persist_transcripts: Literal[False]
    log_conversation_content: Literal[False]


# ============================================================
# Character Configuration
# ============================================================


class CharacterConfig(BaseConfig):
    name: Literal["Margaret"]
    age: Literal[82]
    gender: Literal["female"]
    language: str

    role: Literal["elderly_resident"]
    memory_condition: Literal["mild_memory_loss"]

    personality: list[str] = Field(min_length=1)

    scenario: Literal["reluctant_to_take_a_shower"]

    concerns: list[str] = Field(min_length=1)

    preferences: list[str] = Field(min_length=1)

    initial_response: str


# ============================================================
# Emotional State Configuration
# ============================================================


EmotionScore = Annotated[int, Field(ge=0, le=100)]

EmotionDelta = Annotated[int, Field(ge=-100, le=100)]


class EmotionalState(BaseConfig):
    trust: EmotionScore
    comfort: EmotionScore
    anxiety: EmotionScore
    resistance: EmotionScore


class EmotionChange(BaseConfig):
    trust: EmotionDelta
    comfort: EmotionDelta
    anxiety: EmotionDelta
    resistance: EmotionDelta


class EmotionConfig(BaseConfig):
    initial_state: EmotionalState

    minimum_value: Literal[0]
    maximum_value: Literal[100]

    positive_interaction: EmotionChange
    negative_interaction: EmotionChange

    available_emotions: list[
        Literal[
            "calm",
            "worried",
            "annoyed",
            "embarrassed",
            "hopeful",
        ]
    ] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_emotion_changes(self) -> "EmotionConfig":

        positive = self.positive_interaction
        negative = self.negative_interaction

        if (
            positive.trust < 0
            or positive.comfort < 0
            or positive.anxiety > 0
            or positive.resistance > 0
        ):
            raise ValueError("Invalid positive interaction parameters")

        if (
            negative.trust > 0
            or negative.comfort > 0
            or negative.anxiety < 0
            or negative.resistance < 0
        ):
            raise ValueError("Invalid negative interaction parameters")

        return self


# ============================================================
# Conversation Memory Configuration
# ============================================================


class MemoryConfig(BaseConfig):
    max_recent_turns: PositiveInt
    max_summary_characters: PositiveInt

    remember: list[str] = Field(min_length=1)


# ============================================================
# LLM Generation Parameters
# ============================================================


class LLMParams(BaseConfig):
    temperature: float = Field(ge=0.0, le=2.0)

    max_output_tokens: PositiveInt

    timeout_seconds: float = Field(gt=0)

    max_retries: NonNegativeInt


# ============================================================
# Conversation Behaviour
# ============================================================


class ConversationConfig(BaseConfig):
    max_response_sentences: PositiveInt

    encourage_natural_speech: bool
    allow_hesitation: bool
    avoid_repetition: bool

    allow_refusal: Literal[True]
    require_explicit_consent: Literal[True]


# ============================================================
# Safety Configuration
# ============================================================


class SafetyConfig(BaseConfig):
    enabled: Literal[True]

    pause_on_distress: Literal[True]
    allow_manual_stop: Literal[True]
    require_trainer_guidance: Literal[True]

    distress_response: str


# ============================================================
# Feedback Configuration
# ============================================================


class FeedbackConfig(BaseConfig):
    enabled: Literal[True]

    assessment_categories: list[str] = Field(min_length=3)

    include_strengths: bool
    include_improvements: bool
    include_example_responses: bool
    include_conversation_evidence: bool

    max_output_tokens: PositiveInt

    @model_validator(mode="after")
    def validate_required_categories(self) -> "FeedbackConfig":

        required_categories = {
            "communication",
            "consent",
            "dignity",
        }

        if not required_categories.issubset(self.assessment_categories):
            raise ValueError("Feedback must include communication, consent and dignity")

        return self


# ============================================================
# Root Application Configuration
# ============================================================


class ApplicationConfig(BaseConfig):
    app: AppConfig
    server: ServerConfig
    frontend: FrontendConfig
    logging: LoggingConfig

    llm: LLMConfig
    speech_to_text: SpeechToTextConfig
    text_to_speech: TextToSpeechConfig

    session: SessionConfig
    audio: AudioConfig
    privacy: PrivacyConfig


# ============================================================
# Root Simulation Parameters
# ============================================================


class SimulationParams(BaseConfig):
    character: CharacterConfig
    emotion: EmotionConfig
    memory: MemoryConfig
    llm: LLMParams
    conversation: ConversationConfig
    safety: SafetyConfig
    feedback: FeedbackConfig
