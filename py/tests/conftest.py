"""
Shared test fixtures. Tests never read your .env: they build the settings they need
"""

import pytest

from grootboek_py.config import Settings


@pytest.fixture
def s(monkeypatch: pytest.MonkeyPatch) -> Settings:
    # Default settings, with stand-ins for the logins and the token that only .env holds

    monkeypatch.setenv("DATABASE_URL", "postgresql://test@localhost:5432/test")
    monkeypatch.setenv("AI_DATABASE_URL", "postgresql://test_ai@localhost:5432/test")
    monkeypatch.setenv("AI_TOKEN", "test-token-123")

    return Settings(_env_file=None)
