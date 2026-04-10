from pathlib import Path

import pytest
import scipy.io.wavfile

from music_generation.generators.base import Duration
from music_generation.generators.musicgen import DEFAULT_MODEL, MusicGenBackend


@pytest.mark.slow
def test_musicgen_generates_wav_file(tmp_path: Path) -> None:
    backend = MusicGenBackend(
        model_name=DEFAULT_MODEL,
        max_new_tokens_override=4,
    )

    result = backend.generate(
        description="A mellow lo-fi beat with soft piano and vinyl crackle.",
        duration=Duration.SHORT,
        output_path=tmp_path / "generated_track",
    )

    assert result.audio_path.exists()
    assert result.audio_path.suffix == ".wav"
    assert result.sample_rate > 0
    assert result.duration_seconds > 0
    assert result.backend_name == "MusicGen (Local)"
    assert result.metadata == {"model": DEFAULT_MODEL}

    sample_rate, audio_data = scipy.io.wavfile.read(result.audio_path)
    assert sample_rate == result.sample_rate
    assert audio_data.size > 0
