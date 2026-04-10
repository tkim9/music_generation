"""Local MusicGen backend using Meta's model via HuggingFace transformers."""

from pathlib import Path

import scipy.io.wavfile
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

from music_generation.generators.base import Duration, GenerationResult, GeneratorBackend

# Model variants: "facebook/musicgen-small" (300M), "facebook/musicgen-medium" (1.5B)
DEFAULT_MODEL = "facebook/musicgen-small"


class MusicGenBackend(GeneratorBackend):
    """Local music generation using Meta's MusicGen model."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_new_tokens_override: int | None = None,
    ):
        self._model_name = model_name
        self._max_new_tokens_override = max_new_tokens_override
        self._model = None
        self._processor = None

    @property
    def name(self) -> str:
        return "MusicGen (Local)"

    def is_available(self) -> bool:
        try:
            import transformers  # noqa: F401
            return True
        except ImportError:
            return False

    def _load_model(self):
        if self._model is None:
            self._processor = AutoProcessor.from_pretrained(self._model_name)
            self._model = MusicgenForConditionalGeneration.from_pretrained(
                self._model_name
            )
            if torch.cuda.is_available():
                self._model = self._model.to("cuda")
            # MusicGen's EnCodec decode path currently hits unsupported conv1d
            # operations on Apple MPS for non-trivial generations, so keep the
            # model on CPU there instead of failing at runtime.

    def generate(
        self,
        description: str,
        duration: Duration,
        output_path: Path,
    ) -> GenerationResult:
        self._load_model()

        sample_rate = self._model.config.audio_encoder.sampling_rate

        # Calculate max_new_tokens from duration
        # MusicGen generates ~50 tokens per second of audio
        tokens_per_second = 50
        duration_seconds = duration.seconds or 30  # Default to 30s for "full" locally
        max_new_tokens = self._max_new_tokens_override or (
            tokens_per_second * duration_seconds
        )

        inputs = self._processor(
            text=[description],
            padding=True,
            return_tensors="pt",
        )

        # Move inputs to same device as model
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            audio_values = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
            )

        # audio_values shape: (batch, 1, samples)
        audio_data = audio_values[0, 0].cpu().numpy()

        # Save as WAV
        output_path = output_path.with_suffix(".wav")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        scipy.io.wavfile.write(str(output_path), sample_rate, audio_data)

        actual_duration = len(audio_data) / sample_rate

        return GenerationResult(
            audio_path=output_path,
            sample_rate=sample_rate,
            duration_seconds=actual_duration,
            backend_name=self.name,
            metadata={"model": self._model_name},
        )
