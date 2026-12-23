from pathlib import Path
from typing import Any

import yaml

from simal.exception import ConfigurationError


def read_yaml(file_path: str | Path) -> dict[str, Any]:
    """Read and validate a YAML configuration file."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise ConfigurationError(f"Configuration file not found: {file_path}")

    try:
        with file_path.open("r", encoding="utf-8") as file:
            content = yaml.safe_load(file)

    except yaml.YAMLError as error:
        raise ConfigurationError(f"Invalid YAML syntax in {file_path}") from error

    except (OSError, UnicodeError) as error:
        raise ConfigurationError(
            f"Unable to read configuration file: {file_path}"
        ) from error

    if not isinstance(content, dict) or not content:
        raise ConfigurationError(
            f"Configuration must be a non-empty mapping: {file_path}"
        )

    return content


def create_directories(
    directories: list[str | Path],
) -> None:
    """Create application directories if they do not exist."""

    for directory in directories:
        directory = Path(directory)

        try:
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

        except OSError as error:
            raise ConfigurationError(
                f"Unable to create directory: {directory}"
            ) from error
