import logging

import pytest

from simal.exception import (
    AudioValidationError,
    ConfigurationError,
    FeedbackError,
    LLMError,
    MemoryErrorSimAl,
    SafetyError,
    SessionError,
    SimAlError,
    SpeechToTextError,
    TextToSpeechError,
)
from simal.logger import setup_logger


def test_logger_creation(tmp_path):

    logger = setup_logger(
        name="test_logger",
        log_dir=tmp_path,
    )

    assert isinstance(logger, logging.Logger)

    assert len(logger.handlers) == 2

    assert (tmp_path / "simal.log").exists()


def test_logger_duplicate_handlers(tmp_path):

    logger1 = setup_logger(
        name="duplicate_test",
        log_dir=tmp_path,
    )

    logger2 = setup_logger(
        name="duplicate_test",
        log_dir=tmp_path,
    )

    assert logger1 is logger2

    assert len(logger1.handlers) == 2


def test_logger_writes_message(tmp_path):

    logger = setup_logger(
        name="message_test",
        log_dir=tmp_path,
    )

    logger.info("Testing simAl logger")

    log_content = (tmp_path / "simal.log").read_text(encoding="utf-8")

    assert "Testing simAl logger" in log_content


@pytest.mark.parametrize(
    "exception_class",
    [
        ConfigurationError,
        LLMError,
        SpeechToTextError,
        TextToSpeechError,
        SessionError,
        MemoryErrorSimAl,
        SafetyError,
        FeedbackError,
        AudioValidationError,
    ],
)
def test_exception_inheritance(exception_class):

    assert issubclass(exception_class, SimAlError)


def test_exception_message():

    with pytest.raises(ConfigurationError) as error:
        raise ConfigurationError("Invalid configuration")

    assert str(error.value) == "Invalid configuration"
