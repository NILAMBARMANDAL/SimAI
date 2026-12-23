from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import av

from simal.config.configuration import ConfigurationManager
from simal.exception import AudioValidationError


@dataclass(frozen=True, slots=True)
class AudioMetadata:
    """Validated audio metadata without raw audio content."""

    audio_format: str

    size_bytes: int

    duration_seconds: float

    sample_rate: int

    channels: int

    @property
    def size_mb(self) -> float:
        """Return audio size in megabytes."""

        return round(self.size_bytes / (1024 * 1024), 4)


class AudioValidator:
    """Validate audio before speech recognition."""

    SUPPORTED_FORMATS = {
        "wav": "wav",
        "mp3": "mp3",
        "webm": "matroska",
    }

    def __init__(
        self,
        manager: ConfigurationManager,
    ) -> None:
        self.manager = manager

        self.logger = manager.logger

        self.config = manager.config.audio

        self.max_size_bytes = int(self.config.max_file_size_mb * 1024 * 1024)

        self.max_duration_seconds = self.config.max_duration_seconds

        self.allowed_formats = {
            item.lower().lstrip(".") for item in self.config.allowed_formats
        }

        self.logger.info(
            "Audio validator initialized | max_size=%sMB | max_duration=%ss",
            self.config.max_file_size_mb,
            self.max_duration_seconds,
        )

    # ========================================================
    # Filename Validation
    # ========================================================

    def get_audio_format(
        self,
        filename: str,
    ) -> str:
        """Extract and validate the audio file extension."""

        if not isinstance(filename, str):
            raise AudioValidationError("Audio filename must be a string")

        filename = filename.strip()

        if not filename:
            raise AudioValidationError("Audio filename cannot be empty")

        extension = Path(filename).suffix.lower().lstrip(".")

        if not extension:
            raise AudioValidationError("Audio file extension is missing")

        if extension not in self.allowed_formats:
            raise AudioValidationError("Audio format is not allowed")

        if extension not in self.SUPPORTED_FORMATS:
            raise AudioValidationError("Audio format is unsupported")

        return extension

    # ========================================================
    # File Size Validation
    # ========================================================

    def validate_size(
        self,
        audio_bytes: bytes,
    ) -> None:
        """Validate audio content and file size."""

        if not isinstance(audio_bytes, bytes):
            raise AudioValidationError("Audio content must be bytes")

        if not audio_bytes:
            raise AudioValidationError("Audio content cannot be empty")

        if len(audio_bytes) > self.max_size_bytes:
            raise AudioValidationError(
                f"Audio exceeds the maximum size of {self.config.max_file_size_mb} MB"
            )

    # ========================================================
    # Audio Header Validation
    # ========================================================

    @staticmethod
    def validate_header(
        audio_bytes: bytes,
        audio_format: str,
    ) -> None:
        """Check whether the header matches the file extension."""

        if audio_format == "wav":
            valid = (
                len(audio_bytes) >= 12
                and audio_bytes[:4] == b"RIFF"
                and audio_bytes[8:12] == b"WAVE"
            )

        elif audio_format == "mp3":
            valid = audio_bytes.startswith(b"ID3") or (
                len(audio_bytes) >= 2
                and audio_bytes[0] == 0xFF
                and (audio_bytes[1] & 0xE0) == 0xE0
            )

        elif audio_format == "webm":
            valid = (
                audio_bytes.startswith(b"\x1a\x45\xdf\xa3")
                and b"webm" in audio_bytes[:4096].lower()
            )

        else:
            raise AudioValidationError("Unsupported audio format")

        if not valid:
            raise AudioValidationError(
                "Audio content does not match its file extension"
            )

    # ========================================================
    # Audio Decoding and Duration Validation
    # ========================================================

    def _inspect_audio(
        self,
        audio_bytes: bytes,
        audio_format: str,
    ) -> AudioMetadata:
        """Decode audio in memory and inspect its properties."""

        try:
            with av.open(
                BytesIO(audio_bytes),
                mode="r",
                format=self.SUPPORTED_FORMATS[audio_format],
            ) as container:
                if len(container.streams.audio) != 1:
                    raise AudioValidationError("Exactly one audio stream is required")

                if container.streams.video:
                    raise AudioValidationError("Video streams are not allowed")

                stream = container.streams.audio[0]

                if audio_format == "mp3":
                    if stream.codec_context.name not in {
                        "mp3",
                        "mp3float",
                    }:
                        raise AudioValidationError("Invalid MP3 audio codec")

                if audio_format == "webm":
                    if stream.codec_context.name not in {
                        "opus",
                        "vorbis",
                    }:
                        raise AudioValidationError("Unsupported WebM audio codec")

                sample_rate = 0
                channels = 0
                total_samples = 0

                for frame in container.decode(stream):
                    frame_rate = frame.sample_rate

                    if not frame_rate or frame_rate <= 0:
                        raise AudioValidationError("Invalid audio sample rate")

                    if sample_rate and frame_rate != sample_rate:
                        raise AudioValidationError("Inconsistent audio sample rate")

                    sample_rate = frame_rate

                    channels = len(frame.layout.channels)

                    if channels <= 0:
                        raise AudioValidationError("Invalid audio channel count")

                    total_samples += frame.samples

                    if total_samples > self.max_duration_seconds * sample_rate:
                        raise AudioValidationError(
                            f"Audio exceeds the maximum duration "
                            f"of {self.max_duration_seconds} seconds"
                        )

                if total_samples <= 0 or sample_rate <= 0:
                    raise AudioValidationError("Audio contains no decodable samples")

                duration = total_samples / sample_rate

                return AudioMetadata(
                    audio_format=audio_format,
                    size_bytes=len(audio_bytes),
                    duration_seconds=round(duration, 6),
                    sample_rate=sample_rate,
                    channels=channels,
                )

        except AudioValidationError:
            raise

        except (av.error.FFmpegError, ValueError, OSError) as error:
            raise AudioValidationError(
                "Audio is corrupted or cannot be decoded"
            ) from error

    # ========================================================
    # Main Validation
    # ========================================================

    def validate(
        self,
        audio_bytes: bytes,
        filename: str,
    ) -> AudioMetadata:
        """Perform all configured audio validation checks."""

        audio_format = self.get_audio_format(filename)

        self.validate_size(audio_bytes)

        self.validate_header(
            audio_bytes=audio_bytes,
            audio_format=audio_format,
        )

        metadata = self._inspect_audio(
            audio_bytes=audio_bytes,
            audio_format=audio_format,
        )

        self.logger.info(
            "Audio validated | format=%s | duration=%.3fs | "
            "size=%.4fMB | sample_rate=%d | channels=%d",
            metadata.audio_format,
            metadata.duration_seconds,
            metadata.size_mb,
            metadata.sample_rate,
            metadata.channels,
        )

        return metadata
