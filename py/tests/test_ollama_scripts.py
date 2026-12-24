"""
The smoke test and the benchmark against a fake Ollama: no GPU, no network.

httpx.MockTransport hands every request to a function instead of the network,
so a test decides exactly what "Ollama" answers and can look at exactly what was sent
"""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from grootboek_py.config import Settings
from grootboek_py.ollama_bench import once, verdict
from grootboek_py.ollama_smoke import run_checks

Handler = Callable[[httpx.Request], httpx.Response]


def fake_ollama(*, uses_tools: bool = True, vat_rate: int = 9, dim: int = 1024) -> Handler:
    # An Ollama that answers each of the four checks, with switches to make one misbehave

    def reply(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> httpx.Response:
        message = {"role": "assistant", "content": content, "tool_calls": tool_calls or []}
        return httpx.Response(status_code=200, json={"message": message})

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/api/embed":
            directions = {
                "VAT on hotel accommodation": [1.0, 0.2],
                "btw op hotelovernachtingen": [0.9, 0.3],
                "football match results": [0.0, 1.0],
            }
            vectors = [directions[t] + [0.0] * (dim - 2) for t in body["input"]]
            return httpx.Response(status_code=200, json={"embeddings": vectors})
        if "format" in body:
            answer = {"account": "Office costs", "vat_rate": vat_rate, "confidence": 0.8}
            return reply(json.dumps(answer))
        if "tools" in body and body["messages"][-1]["role"] == "user":
            if not uses_tools:
                return reply("A hotel stay is taxed at 21%.")
            call = {"function": {"name": "get_vat_rate", "arguments": {"category": "hotel"}}}
            return reply(tool_calls=[call])
        if "tools" in body:
            return reply("A hotel stay in 2026 is taxed at 21%.")
        return reply("pong")

    return handle


def client_for(handler: Handler) -> httpx.Client:
    return httpx.Client(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler=handler)
    )


def test_all_four_checks_pass_against_a_model_that_behaves(
    s: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_checks(client_for(fake_ollama()), s=s) == 4
    out = capsys.readouterr().out
    assert out.count("PASS") == 4
    assert 'called get_vat_rate({"category": "hotel"})' in out


def test_a_model_that_answers_in_text_fails_only_the_tool_check(
    s: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_checks(client_for(fake_ollama(uses_tools=False)), s=s) == 3
    assert "FAIL tool calling: no tool call; model said: A hotel" in capsys.readouterr().out


def test_structured_output_is_checked_again_after_ollama(
    s: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_checks(client_for(fake_ollama(vat_rate=6)), s=s) == 3
    assert "FAIL structured output" in capsys.readouterr().out


def test_every_benchmark_call_starts_with_its_own_run_number() -> None:
    sent: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["messages"][0]["content"])
        timing = {
            "prompt_eval_count": 120,
            "prompt_eval_duration": 60_000_000,
            "eval_count": 40,
            "eval_duration": 800_000_000,
            "load_duration": 0,
            "total_duration": 900_000_000,
        }

        return httpx.Response(status_code=200, json=timing)

    timing = once(client_for(handle), "qwen3.5:9b", 16384, 3)
    assert sent[0].startswith("Run 3.\n")
    assert (timing.prompt_tokens, timing.output_tokens, timing.total_ns) == (120, 40, 900_000_000)


def test_parallel_calls_count_as_helping_only_when_clearly_faster() -> None:
    assert verdict(wall_ms=2000, sequential_ms=4000).startswith("Parallel requests help")
    assert verdict(wall_ms=3500, sequential_ms=4000).startswith("Parallel requests do not")
