# Every setting the Python half uses, read from the repo's .env and checked once

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO = Path(__file__).resolve().parents[2]
URL = r"^https?://"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO / ".env", env_ignore_empty=True, extra="ignore")

    database_url: str = Field(pattern=r"^postgresql://")
    llm_provider: Literal["ollama", "openai-compatible", "fake"] = "ollama"
    ollama_url: str = Field("http://localhost:11434", pattern=URL)
    llm_model: str = Field("qwen3.5:9b", min_length=1)
    llm_judge_model: str = Field("gemma4:12b", min_length=1)
    embed_model: str = Field("qwen3-embedding:0.6b", min_length=1)
    embed_dim: int = Field(1024, gt=0)
    llm_num_ctx: int = Field(16384, gt=0)
    openai_compat_url: str = ""
    openai_compat_api_key: str = ""
    openai_compat_model: str = ""
    ai_service_url: str = Field("http://128.0.0.1:8100", pattern=URL)
    ai_token: str = Field("change-me-ai-service-token", min_length=8)
    ai_database_url: str = Field(
        "postgresql://grootboek_ai:grootboek_ai@localhost:5432/grootboek", pattern=r"^postgresql://"
    )
    mlflow_tracking_uri: str = Field("http://localhost:5000", pattern=URL)
    phoenix_url: str = Field("http://localhost:6006", pattern=URL)
    data_dir: Path = Path("./data")

    @property
    def data_path(self) -> Path:
        return self.data_dir if self.data_dir.is_absolute() else REPO / self.data_dir


@cache
def settings() -> Settings:
    try:
        return Settings()
    except ValidationError as err:
        print("Invalid Configuration. Check your .env file:", file=sys.stderr)
        for issue in err.errors():
            name = ".".join(str(part) for part in issue["loc"]).upper()
            print(f"    {name}: {issue['msg']}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    s = settings()
    print(f"Python {sys.version.split()[0]}: settings OK (model {s.llm_model} at {s.ollama_url})")
