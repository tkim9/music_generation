"""Abstract base class for music generation backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Duration(Enum):
    """Supported generation durations."""

    SHORT = "30s"
    MEDIUM = "1m"
    FULL = "full"

    @property
    def seconds(self) -> int | None:
        """Return duration in seconds, or None for full-length."""
        match self:
            case Duration.SHORT:
                return 30
            case Duration.MEDIUM:
                return 60
            case Duration.FULL:
                return None  # Backend decides


@dataclass
class GenerationResult:
    """Result from a music generation backend."""

    audio_path: Path
    sample_rate: int
    duration_seconds: float
    backend_name: str
    metadata: dict | None = None


class GeneratorBackend(ABC):
    """Abstract interface for music generation backends.

    To add a new backend:
    1. Subclass GeneratorBackend
    2. Implement name, is_available(), and generate()
    3. Register it in generators/__init__.py
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable backend name."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is configured and ready to use."""
        ...

    @abstractmethod
    def generate(
        self,
        description: str,
        duration: Duration,
        output_path: Path,
    ) -> GenerationResult:
        """Generate music from a text description.

        Args:
            description: Detailed music description from the LangChain chain.
            duration: Desired duration.
            output_path: Where to save the .wav file.

        Returns:
            GenerationResult with the path to the generated audio.
        """
        ...
