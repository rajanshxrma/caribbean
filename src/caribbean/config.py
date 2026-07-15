"""Environment-driven settings, loaded once at process start."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CARIBBEAN_", env_file=".env", extra="ignore")

    database_url: str
    # Both optional: Voyage has no local-dev fallback (embeddings.py needs a
    # real key), Anthropic falls back to the `ant auth login` profile chain
    # when unset (see generator.py). Required only at the call site that
    # actually needs them, not at process start.
    voyage_api_key: str = ""
    anthropic_api_key: str = ""
    api_keys: str = ""  # comma-separated allowed client API keys
    embedding_model: str = "voyage-3.5"
    embedding_dim: int = 1024
    generation_model: str = "claude-opus-4-8"
    rate_limit_per_minute: int = 60

    @property
    def allowed_api_keys(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


settings = Settings()
