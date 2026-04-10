"""Music generation backends."""

from music_generation.generators.base import GeneratorBackend, GenerationResult
from music_generation.generators.musicgen import MusicGenBackend
from music_generation.generators.suno import SunoBackend

__all__ = ["GeneratorBackend", "GenerationResult", "MusicGenBackend", "SunoBackend"]
