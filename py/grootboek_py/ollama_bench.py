"""
Measures how fast the local model really is on your GPU

Later design choices (how many lines per run, how much context, how many calls at once) rest on
these numbers. Run from /py (needs GPU):
    - uv run python -m grootboek_py.ollama_bench
    - uv run python -m grootboek_py.ollama_bench --runs 10 --parallel 2
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx

from grootboek_py.config import settings

# A prompt shaped like the real work: one bank transaction plus a short chart of accounts.
PROMPT = """
You categorise bank transactions for a Dutch SME.
Chart of accounts: 4300 Office supplies, 4310 Software and subscriptions, 4400 Travel and
accommodation, 4410 Business meals, 4700 Bank charges, 8000 Revenue from services.
Transaction: 2026-08-14, -EUR 189.00, counterparty "Hotel Arena Amsterdam",
description "Overnachting 13-08 klantbezoek".
Answer with JSON: {"account_code": string, "vat_rate": number, "reason": string}
"""


@dataclass(frozen=True)
class Timing:
    # What Ollama reports about one call. Durations are in nanoseconds.

    prompt_tokens: int
    prompt_ns: int
    output_tokens: int
    output_ns: int
    load_ns: int
    total_ns: int


def per_second(count: int, ns: int) -> float:
    return count / (ns / 1e9) if ns > 0 else 0.0


def once(client: httpx.Client, model: str, num_ctx: int, run: int) -> Timing:
    # One call. The run number goes first, so no call can reuse the previous call's prompt

    res = client.post(
        "/api/chat",
        json={
            "model": model,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": 0, "num_ctx": num_ctx},
            "messages": [{"role": "user", "content": f"Run {run}.\n{PROMPT}"}],
        },
    )
    res.raise_for_status()
    body = res.json()
    return Timing(
        prompt_tokens=body.get("prompt_eval_count", 0),
        prompt_ns=body.get("prompt_eval_duration", 0),
        output_tokens=body.get("eval_count", 0),
        output_ns=body.get("eval_duration", 0),
        load_ns=body.get("load_duration", 0),
        total_ns=body.get("total_duration", 0),
    )


def verdict(wall_ms: float, sequential_ms: float) -> str:
    # Parallel calls help only if they finish clearly sooner than the same calls in a row

    if wall_ms < sequential_ms * 0.8:
        message = (
            f"Parallel requests help on your machine: [wall_ms: {wall_ms:.3f}, sequential_ms: "
            f"{sequential_ms:.3f}] keep OLLAMA_NUM_PARALLEL above 1."
        )
        return message

    message = (
        f"Parallel requests do not help much: [wall_ms: {wall_ms:.3f}, sequential_ms: "
        f"{sequential_ms:.3f}] OLLAMA_NUM_PARALLEL=1 is fine."
    )

    return message


def main() -> int:
    s = settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--model", type=str, default=s.llm_model)
    args = parser.parse_args()

    with httpx.Client(base_url=s.ollama_url, timeout=300) as client:
        print(f"Benchmarking {args.model} ({args.runs} runs, then {args.parallel} in parallel)")
        print("Warm-up call (loads the model into GPU memmory)...")
        warm = once(client=client, model=args.model, num_ctx=s.llm_num_ctx, run=0)
        print(f"    load time {warm.load_ns / 1e6:.0f} ms (near 0 means it was already loaded)")

        rows = [
            once(client=client, model=args.model, num_ctx=s.llm_num_ctx, run=i + 1)
            for i in range(args.runs)
        ]
        print("\n  run | prompt tok | prompt tok/s | output tok | output tok/s | total ms")
        for i, r in enumerate(rows, start=1):
            read_speed = per_second(count=r.prompt_tokens, ns=r.prompt_ns)
            write_speed = per_second(count=r.output_tokens, ns=r.output_ns)
            print(
                f"  {i:>3} | {r.prompt_tokens:>10} | {read_speed:>12.0f} | {r.output_tokens:>9}"
                f"  | {write_speed:>12.1f} | {r.total_ns / 1e6:>8.0f}"
            )
        speed = statistics.mean(per_second(count=r.output_tokens, ns=r.output_ns) for r in rows)
        call_ms = statistics.mean(r.total_ns for r in rows) / 1e6
        print(f"\nAverage: {speed:.1f} output tok/s, {call_ms:.0f} ms per call")

        # Does sending several requests at once finish sooner than one by one?

        n = args.parallel
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as pool:
            list(
                pool.map(
                    lambda i: once(
                        client=client, model=args.model, num_ctx=s.llm_num_ctx, run=100 + i
                    ),
                    range(n),
                )
            )
        wall_ms = (time.perf_counter() - started) * 1000
        sequential_ms = call_ms * n
        print(
            f"{n} parallel calls took {wall_ms:.0f} ms  "
            f"(one by one would take about {sequential_ms:.0f} ms)."
        )
        print(verdict(wall_ms=wall_ms, sequential_ms=sequential_ms))

    return 0


if __name__ == "__main__":
    sys.exit(main())
