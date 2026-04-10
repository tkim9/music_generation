"""Application configuration."""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """App settings loaded from environment variables."""

    anthropic_api_key: str = ""
    suno_api_key: str = ""
    suno_api_base_url: str = "https://studio-api.suno.ai/api"

    output_dir: Path = Path("output")
    default_sample_rate: int = 32000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
