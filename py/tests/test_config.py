from pathlib import Path

import pytest

from grootboek_py.config import REPO, Settings, settings


def logins(monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings without a default: the logins and the token, which only .env holds"""
    monkeypatch.setenv("DATABASE_URL", "postgresql://test@localhost:5432/test")
    monkeypatch.setenv("AI_DATABASE_URL", "postgresql://test_ai@localhost:5432/test")
    monkeypatch.setenv("AI_TOKEN", "test-token-123")


def test_defaults_fill_everything_but_the_database(monkeypatch: pytest.MonkeyPatch) -> None:
    logins(monkeypatch=monkeypatch)
    s = Settings(_env_file=None)
    assert s.llm_model == "qwen3.5:9b"
    assert s.embed_dim == 1024
    assert s.data_path == REPO / "data"


def test_an_empty_value_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    logins(monkeypatch=monkeypatch)
    monkeypatch.setenv("LLM_MODEL", "")
    assert Settings(_env_file=None).llm_model == "qwen3.5:9b"


def test_numbers_arrive_as_text_and_are_converted(monkeypatch: pytest.MonkeyPatch) -> None:
    logins(monkeypatch=monkeypatch)
    monkeypatch.setenv("EMBED_DIM", "768")
    assert Settings(_env_file=None).embed_dim == 768


def test_an_absolute_data_dir_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    logins(monkeypatch=monkeypatch)
    monkeypatch.setenv("DATA_DIR", "/srv/grootboek-data")
    assert Settings(_env_file=None).data_path == Path("/srv/grootboek-data")


def test_a_bad_value_stops_with_its_name(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATABASE_URL", "mysql://localhost/grootboek")
    settings.cache_clear()
    with pytest.raises(SystemExit):
        settings()
    settings.cache_clear()
    assert "DATABASE_URL: String should match pattern" in capsys.readouterr().err
