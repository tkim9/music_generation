"""Ad hoc local MusicGen runner with editable prompt/settings."""

from __future__ import annotations

import datetime
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from music_generation.config import settings  # noqa: E402
from music_generation.generators.base import Duration  # noqa: E402
from music_generation.generators.musicgen import DEFAULT_MODEL, MusicGenBackend  # noqa: E402


# Edit these values before running the script.
PROMPT = "A mellow lo-fi beat with soft piano, warm bass, and vinyl crackle."
DURATION = Duration.SHORT
MODEL_NAME = DEFAULT_MODEL
OUTPUT_STEM = "adhoc_musicgen"
# Use a small preview by default. A full 30s local generation can take a long time.
MAX_NEW_TOKENS_OVERRIDE: int | None = 2048


def _resolve_max_new_tokens(duration: Duration, override: int | None) -> int:
    if override is not None:
        return override

    tokens_per_second = 50
    duration_seconds = duration.seconds or 30
    return tokens_per_second * duration_seconds


def main() -> None:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = settings.output_dir / f"{OUTPUT_STEM}_{timestamp}"
    max_new_tokens = _resolve_max_new_tokens(
        duration=DURATION,
        override=MAX_NEW_TOKENS_OVERRIDE,
    )

    backend = MusicGenBackend(
        model_name=MODEL_NAME,
        max_new_tokens_override=max_new_tokens,
    )

    print(f"Loading model: {MODEL_NAME}")
    backend._load_model()
    device = next(backend._model.parameters()).device
    print(f"Using device: {device}")
    print(f"Generating with max_new_tokens={max_new_tokens}")
    print("Tip: increase `MAX_NEW_TOKENS_OVERRIDE` gradually once the preview works.")

    result = backend.generate(
        description=PROMPT,
        duration=DURATION,
        output_path=output_path,
    )

    print(f"Generated: {result.audio_path}")
    print(f"Backend: {result.backend_name}")
    print(f"Duration: {result.duration_seconds:.2f}s")
    print(f"Sample rate: {result.sample_rate} Hz")
    print(f"Metadata: {result.metadata}")


if __name__ == "__main__":
    main()
