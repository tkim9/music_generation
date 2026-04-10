"""Suno API backend for music generation."""

import time
from pathlib import Path

import httpx
import scipy.io.wavfile

from music_generation.config import settings
from music_generation.generators.base import Duration, GenerationResult, GeneratorBackend

# Suno API docs: https://docs.suno.com/api
# Endpoints:
#   POST /v2/clips - Generate music
#   GET  /v2/clips/{id} - Poll for completion


class SunoBackend(GeneratorBackend):
    """Music generation via the Suno API."""

    def __init__(self):
        self._base_url = "https://apigateway.suno.ai"
        self._poll_interval = 5  # seconds
        self._max_wait = 300  # 5 minutes max

    @property
    def name(self) -> str:
        return "Suno (API)"

    def is_available(self) -> bool:
        return bool(settings.suno_api_key)

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {settings.suno_api_key}",
            "Content-Type": "application/json",
        }

    def _duration_param(self, duration: Duration) -> dict:
        """Map duration enum to Suno API parameters."""
        match duration:
            case Duration.SHORT:
                return {"duration": 30}
            case Duration.MEDIUM:
                return {"duration": 60}
            case Duration.FULL:
                return {}  # Let Suno decide full length

    def generate(
        self,
        description: str,
        duration: Duration,
        output_path: Path,
    ) -> GenerationResult:
        if not self.is_available():
            raise RuntimeError(
                "Suno API key not configured. Set SUNO_API_KEY in your .env file."
            )

        # Step 1: Submit generation request
        payload = {
            "prompt": description,
            "make_instrumental": True,
            **self._duration_param(duration),
        }

        with httpx.Client(timeout=30) as client:
            response = client.post(
                f"{self._base_url}/v2/clips",
                headers=self._headers(),
                json=payload,
            )
            response.raise_for_status()
            result = response.json()

            clip_id = result["id"]

            # Step 2: Poll until generation is complete
            elapsed = 0
            while elapsed < self._max_wait:
                status_response = client.get(
                    f"{self._base_url}/v2/clips/{clip_id}",
                    headers=self._headers(),
                )
                status_response.raise_for_status()
                status_data = status_response.json()

                if status_data.get("status") == "complete":
                    audio_url = status_data["audio_url"]
                    break
                elif status_data.get("status") == "error":
                    raise RuntimeError(
                        f"Suno generation failed: {status_data.get('error', 'Unknown error')}"
                    )

                time.sleep(self._poll_interval)
                elapsed += self._poll_interval
            else:
                raise TimeoutError(
                    f"Suno generation timed out after {self._max_wait}s"
                )

            # Step 3: Download the audio file
            audio_response = client.get(audio_url)
            audio_response.raise_for_status()

        # Save to output path
        output_path = output_path.with_suffix(".wav")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # If Suno returns WAV directly, write it; otherwise handle MP3 conversion
        content_type = audio_response.headers.get("content-type", "")
        if "wav" in content_type:
            output_path.write_bytes(audio_response.content)
        else:
            # Suno may return MP3 — save raw and note in metadata
            # For MVP, save as-is with .mp3 extension and convert
            mp3_path = output_path.with_suffix(".mp3")
            mp3_path.write_bytes(audio_response.content)
            # Try to convert with ffmpeg if available
            import subprocess

            try:
                subprocess.run(
                    ["ffmpeg", "-i", str(mp3_path), "-y", str(output_path)],
                    capture_output=True,
                    check=True,
                )
                mp3_path.unlink()
            except (subprocess.CalledProcessError, FileNotFoundError):
                # ffmpeg not available — keep the mp3
                output_path = mp3_path

        # Read back to get duration info
        if output_path.suffix == ".wav":
            sr, data = scipy.io.wavfile.read(str(output_path))
            actual_duration = len(data) / sr
        else:
            sr = 44100  # Assume standard for MP3
            actual_duration = duration.seconds or 120

        return GenerationResult(
            audio_path=output_path,
            sample_rate=sr,
            duration_seconds=actual_duration,
            backend_name=self.name,
            metadata={
                "clip_id": clip_id,
                "suno_status": status_data,
            },
        )
