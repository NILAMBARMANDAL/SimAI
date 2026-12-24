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


Probability = Annotated[
    float,
    Field(ge=0.0, le=1.0),
]


class RecallErrorDistribution(BaseConfig):
    """Probability distribution for imperfect recall."""

    uncertain: Probability
    partial: Probability
    confused: Probability
    forgotten: Probability

    @model_validator(mode="after")
    def validate_distribution(
        self,
    ) -> "RecallErrorDistribution":

        total = self.uncertain + self.partial + self.confused + self.forgotten

        if abs(total - 1.0) > 1e-6:
            raise ValueError("Recall error probabilities must sum to 1.0")

        return self


class MemoryStrengthConfig(BaseConfig):
    """Initial recall strength by memory category."""

    student_name: Probability
    promise: Probability
    concern: Probability
    preference: Probability

    agreed_action: Literal[1.0]
    refusal: Literal[1.0]


class RecallConfig(BaseConfig):
    """Configuration for simulated memory recall."""

    enabled: bool

    initial_strength: Probability

    minimum_strength: Probability

    maximum_strength: Probability

    reinforcement_increment: float = Field(
        gt=0.0,
        le=1.0,
    )

    decay_per_turn: Probability

    decay_after_turns: NonNegativeInt

    forgetfulness_cooldown: NonNegativeInt

    max_error_probability: Probability

    guaranteed_recall_after_reminder: bool

    error_distribution: RecallErrorDistribution

    protected_memory_types: list[
        Literal[
            "refusal",
            "agreed_action",
        ]
    ] = Field(min_length=2)

    initial_strength_by_type: MemoryStrengthConfig

    @model_validator(mode="after")
    def validate_recall_settings(
        self,
    ) -> "RecallConfig":

        if self.minimum_strength >= self.maximum_strength:
            raise ValueError("Minimum strength must be smaller than maximum strength")

        if not (
            self.minimum_strength <= self.initial_strength <= self.maximum_strength
        ):
            raise ValueError(
                "Initial strength must be within the configured strength limits"
            )

        required_protected_types = {
            "refusal",
            "agreed_action",
        }

        if not required_protected_types.issubset(self.protected_memory_types):
            raise ValueError("Refusals and agreed actions must remain protected")

        ordinary_strengths = {
            "student_name": (self.initial_strength_by_type.student_name),
            "promise": (self.initial_strength_by_type.promise),
            "concern": (self.initial_strength_by_type.concern),
            "preference": (self.initial_strength_by_type.preference),
        }

        for memory_type, strength in ordinary_strengths.items():
            if not (self.minimum_strength <= strength <= self.maximum_strength):
                raise ValueError(f"Invalid initial recall strength for {memory_type}")

        return self


class MemoryConfig(BaseConfig):
    """Configuration for session-based memory."""

    max_recent_turns: PositiveInt

    max_summary_characters: PositiveInt

    max_memories: PositiveInt

    remember: list[str] = Field(min_length=1)

    recall: RecallConfig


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


class TTSParams(BaseConfig):
    """Speech generation and reliability parameters."""

    enabled: bool = True

    development_mode: bool = True

    model: Literal["gemini-3.8-flash-tts"] = "gemini-3.8-flash-tts"

    timeout_seconds: float = Field(
        default=20.0,
        gt=0,
        le=120,
    )

    rate_limit_cooldown_seconds: PositiveInt = Field(
        default=60,
        le=86400,
    )


class SimulationParams(BaseConfig):
    character: CharacterConfig
    emotion: EmotionConfig
    memory: MemoryConfig
    llm: LLMParams
    tts: TTSParams = Field(default_factory=TTSParams)
    conversation: ConversationConfig
    safety: SafetyConfig
    feedback: FeedbackConfig
