from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # extra="ignore": .env also carries POSTGRES_USER/PASSWORD/DB for docker-compose,
    # which aren't fields the app itself needs.
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str
    # Optional: retrieval-only eval runs never call an LLM, so a clone with no
    # key can still reproduce every hit@5/MRR row in the README.
    openai_api_key: str = ""

    # Both blank by default so the decision lives in src/providers/llm.py, the
    # one place model ids belong. These exist to pin a different version or
    # point at an OpenAI-compatible endpoint without editing code.
    openai_model: str = ""
    openai_base_url: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
