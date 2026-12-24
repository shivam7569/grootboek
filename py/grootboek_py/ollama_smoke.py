"""
Four checks that the local model can do what the agents will need.
Plain chat, structured JSON output, tool calling and embeddings, each against Ollama's own API.
Run from /py: uv run python -m grootboek_py.ollama_smoke
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from grootboek_py.config import Settings, settings

Message = dict[str, Any]

VAT_TOOL = {
    "type": "function",
    "function": {
        "name": "get_vat_rate",
        "description": "Returns the Dutch VAT rate in percent for a product or service category.",
        "parameters": {
            "type": "object",
            "properties": {"category": {"type": "string", "description": "e.g. food, hotel"}},
            "required": ["category"],
        },
    },
}


class Answer(BaseModel):
    # The shape the structured0output check asks for

    account: Literal["Office costs", "Travel", "Software", "Meals"]
    vat_rate: Literal[0, 9, 21]
    confidence: float = Field(ge=0, le=1)


def chat(client: httpx.Client, s: Settings, **body: Any) -> Message:
    # One non-streaming call to /api/chat. Returns the model's message

    request = {
        "model": s.llm_model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": s.llm_num_ctx},
        **body,
    }
    res = client.post("/api/chat", json=request)
    res.raise_for_status()
    message: Message = res.json()["message"]

    return message


def check_chat(client: httpx.Client, s: Settings) -> str:
    # Can we get any sensible answer back?

    ask = "Reply with exactly one word: pong"
    reply = chat(client=client, s=s, messages=[{"role": "user", "content": ask}])
    if "pong" not in reply["content"].lower():
        raise ValueError(f'expected "pong", got: {reply["content"]}')
    return f"-> {reply['content'].strip()}"


def check_structured(client: httpx.Client, s: Settings) -> str:
    # Ollama constraints the model to a JSON schema; pydantic checks the answer again

    question = (
        "A Dutch company paid EUR 12.10 at a supermarket for coffee and milk for the office. "
        "Which account fits best, and what Dutch VAT rate applies to food?"
    )
    reply = chat(
        client=client,
        s=s,
        messages=[{"role": "user", "content": question}],
        format=Answer.model_json_schema(),
    )
    answer = Answer.model_validate_json(reply["content"])

    return f"-> {answer.model_dump_json()}"


def check_tools(client: httpx.Client, s: Settings) -> str:
    # The model must ask us to run a tool, then use its result

    ask = "Use the tool to find the Dutch VAT rate for a hotel stay in 2026, then answer."
    messages: list[Message] = [{"role": "user", "content": ask}]
    first = chat(client=client, s=s, messages=messages, tools=[VAT_TOOL])
    print(first)
    calls = first.get("tool_calls") or []
    if not calls:
        raise ValueError(f"no tool call; model said: {first['content']}")
    call = calls[0]["function"]
    if call["name"] != "get_vat_rate":
        raise ValueError(f"wrong tool {call['name']}")
    messages.append(first)
    messages.append(
        {"role": "tool", "tool_name": "get_vat_rate", "content": json.dumps({"rate": 21})}
    )
    second = chat(client=client, s=s, messages=messages, tools=[VAT_TOOL])
    if "21" not in second["content"]:
        raise ValueError(f"final answer ignored the tool result: {second['content']}")
    return f"-> called {call['name']}({json.dumps(call['arguments'])})"


def cosine(a: list[float], b: list[float]) -> float:
    # 1 means the same direction, 0 means unrelated

    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def check_embeddings(client: httpx.Client, s: Settings) -> str:
    # Related texts must be closer than unrelated ones, in any language

    texts = ["VAT on hotel accommodation", "btw op hotelovernachtingen", "football match results"]
    res = client.post("/api/embed", json={"model": s.embed_model, "input": texts})
    res.raise_for_status()
    vectors: list[list[float]] = res.json()["embeddings"]
    if len(vectors[0]) != s.embed_dim:
        raise ValueError(f"expected {s.embed_dim} dimensions, got {len(vectors[0])}")
    related, unrelated = cosine(vectors[0], vectors[1]), cosine(vectors[0], vectors[2])
    if related <= unrelated:
        raise ValueError(f"related {related:.3f} <= unrelated {unrelated:.3f}")
    return f"-> related {related:.3f} vs unrelated {unrelated:.3f}"


CHECKS: list[tuple[str, Callable[[httpx.Client, Settings], str]]] = [
    ("chat", check_chat),
    ("structured output", check_structured),
    ("tool calling", check_tools),
    ("embeddings", check_embeddings),
]


def run_checks(client: httpx.Client, s: Settings) -> int:
    # Runs every check, prints one line each, and returns how many passed
    passed = 0
    for name, fn in CHECKS:
        started = time.perf_counter()
        try:
            detail = fn(client, s)
        except Exception as err:
            print(f"    FAIL {name}: {err}")
            continue
        ms = round((time.perf_counter() - started) * 1000)
        print(f"    PASS {name} ({ms} ms) {detail}")
        passed += 1

    return passed


def main() -> int:
    s = settings()
    print(f"Smoke-testing {s.llm_model} and {s.embed_model} at {s.ollama_url}")
    with httpx.Client(base_url=s.ollama_url, timeout=120) as client:
        passed = run_checks(client=client, s=s)
    print(f"{passed}/{len(CHECKS)} checks passed")

    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
