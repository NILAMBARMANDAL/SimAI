import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from simal.config.configuration import ConfigurationManager
from simal.entity.config_entity import (
    ApplicationConfig,
    EmotionalState,
    SimulationParams,
)
from simal.exception import ConfigurationError
from simal.utils.common import create_directories, read_yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def config_root(tmp_path, monkeypatch):

    shutil.copytree(
        PROJECT_ROOT / "config",
        tmp_path / "config",
    )

    for key in (
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "TTS_API_KEY",
        "TTS_VOICE_ID",
        "APP_ENV",
    ):
        monkeypatch.delenv(key, raising=False)

    return tmp_path


@pytest.fixture
def manager(config_root):

    return ConfigurationManager(project_root=config_root)


# ============================================================
# Configuration Manager Tests
# ============================================================


def test_configuration_initialization(manager):

    assert manager.config is not None
    assert manager.params is not None
    assert manager.settings is not None


def test_application_name(manager):

    assert manager.config.app.name == "SimAI"


def test_character_identity(manager):

    assert manager.params.character.name == "Margaret"
    assert manager.params.character.age == 82
    assert manager.params.character.gender == "female"


def test_initial_emotional_state(manager):

    state = manager.params.emotion.initial_state

    assert state.trust == 30
    assert state.comfort == 25
    assert state.anxiety == 60
    assert state.resistance == 75


def test_voice_consistency(manager):

    voice = manager.config.text_to_speech

    assert voice.voice_gender == "female"
    assert voice.allow_voice_switching is False
    assert voice.allow_system_voice_fallback is False
    assert voice.fallback_mode == "text_only"


def test_safety_configuration(manager):

    safety = manager.params.safety

    assert safety.enabled is True
    assert safety.pause_on_distress is True
    assert safety.allow_manual_stop is True
    assert safety.require_trainer_guidance is True


def test_privacy_configuration(manager):

    privacy = manager.config.privacy

    assert privacy.store_audio is False
    assert privacy.persist_transcripts is False
    assert privacy.log_conversation_content is False


def test_memory_configuration(manager):

    assert manager.params.memory.max_recent_turns > 0

    assert "student_name" in manager.params.memory.remember


def test_feedback_categories(manager):

    categories = manager.params.feedback.assessment_categories

    assert "communication" in categories
    assert "consent" in categories
    assert "dignity" in categories


# ============================================================
# Utility Tests
# ============================================================


def test_read_valid_yaml(config_root):

    data = read_yaml(config_root / "config" / "config.yaml")

    assert isinstance(data, dict)
    assert "app" in data


def test_missing_yaml_file(tmp_path):

    with pytest.raises(ConfigurationError):
        read_yaml(tmp_path / "missing.yaml")


def test_invalid_yaml(tmp_path):

    file_path = tmp_path / "invalid.yaml"

    file_path.write_text(
        "character: [invalid",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError):
        read_yaml(file_path)


def test_empty_yaml(tmp_path):

    file_path = tmp_path / "empty.yaml"

    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ConfigurationError):
        read_yaml(file_path)


def test_directory_creation(tmp_path):

    directory = tmp_path / "test" / "nested"

    create_directories([directory])

    assert directory.is_dir()


# ============================================================
# Validation Tests
# ============================================================


@pytest.mark.parametrize(
    "invalid_score",
    [-1, 101, 150],
)
def test_invalid_emotion_score(invalid_score):

    with pytest.raises(ValidationError):
        EmotionalState(
            trust=invalid_score,
            comfort=25,
            anxiety=60,
            resistance=75,
        )


def test_reject_male_voice(config_root):

    data = read_yaml(config_root / "config" / "config.yaml")

    data["text_to_speech"]["voice_gender"] = "male"

    with pytest.raises(ValidationError):
        ApplicationConfig.model_validate(data)


def test_reject_disabled_safety(config_root):

    data = read_yaml(config_root / "config" / "params.yaml")

    data["safety"]["enabled"] = False

    with pytest.raises(ValidationError):
        SimulationParams.model_validate(data)


def test_reject_audio_storage(config_root):

    data = read_yaml(config_root / "config" / "config.yaml")

    data["privacy"]["store_audio"] = True

    with pytest.raises(ValidationError):
        ApplicationConfig.model_validate(data)


def test_reject_missing_feedback_category(config_root):

    data = read_yaml(config_root / "config" / "params.yaml")

    data["feedback"]["assessment_categories"] = [
        "communication",
        "empathy",
        "patience",
    ]

    with pytest.raises(ValidationError):
        SimulationParams.model_validate(data)


# ============================================================
# Credential Tests
# ============================================================


def test_missing_gemini_key(manager):

    with pytest.raises(
        ConfigurationError,
        match="GEMINI_API_KEY",
    ):
        manager.validate_api_keys(require_llm=True)


def test_missing_groq_key(manager):

    with pytest.raises(
        ConfigurationError,
        match="GROQ_API_KEY",
    ):
        manager.validate_api_keys(require_stt=True)


def test_missing_tts_key(manager):

    with pytest.raises(
        ConfigurationError,
        match="TTS_API_KEY",
    ):
        manager.validate_api_keys(require_tts=True)


def test_missing_voice_id(manager):
    """Reject missing YAML and environment voice identifiers."""

    tts_config = manager.config.text_to_speech.model_copy(update={"voice_id": None})

    manager.config = manager.config.model_copy(update={"text_to_speech": tts_config})

    manager.settings = manager.settings.model_copy(update={"tts_voice_id": None})

    with pytest.raises(
        ConfigurationError,
        match="voice ID is not configured",
    ):
        manager.get_voice_id()


def test_valid_api_keys(config_root, monkeypatch):

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("TTS_API_KEY", "test-tts")

    manager = ConfigurationManager(config_root)

    manager.validate_api_keys(
        require_llm=True,
        require_stt=True,
        require_tts=True,
    )


def test_configured_voice_id(config_root, monkeypatch):
    """Accept an environment voice ID when YAML is unset."""

    monkeypatch.setenv(
        "TTS_VOICE_ID",
        "test-margaret-voice",
    )

    manager = ConfigurationManager(config_root)

    tts_config = manager.config.text_to_speech.model_copy(update={"voice_id": None})

    manager.config = manager.config.model_copy(update={"text_to_speech": tts_config})

    assert manager.get_voice_id() == "test-margaret-voice"


def test_summary_excludes_credentials(
    config_root,
    monkeypatch,
):

    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "secret-test-value",
    )

    manager = ConfigurationManager(config_root)

    summary = manager.get_summary()

    assert "secret-test-value" not in str(summary)
    assert "gemini_api_key" not in summary
