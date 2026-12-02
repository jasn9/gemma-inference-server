#!/usr/bin/env python3
"""Compare Python (PyTorch), C++20, and Rust Gemma inference servers side by side.

Verifies that all three implementations produce identical greedy outputs from
the same `model.safetensors` checkpoint and compares:
  1. Single-request streaming SSE latency (TTFT, Avg ITL, tok/s)
  2. Continuous batching burst throughput (6 concurrent requests across 4 slots)
  3. KV Cache ON vs OFF benchmark (40 tokens)
"""

from __future__ import annotations

import asyncio
import json
import sys
import httpx

DEFAULT_SERVERS = [
    ("Python (PyTorch)", "http://127.0.0.1:8000"),
    ("C++20 (Native)", "http://127.0.0.1:8001"),
    ("Rust (Axum)", "http://127.0.0.1:8002"),
]

PROMPT = "What is prefill vs decode in LLM inference?"


async def benchmark_server(name: str, base_url: str) -> dict:
    async with httpx.AsyncClient(timeout=60.0) as client:
        health = (await client.get(f"{base_url}/health")).json()

        # 1. Greedy SSE streaming request
        stream_payload = {
            "model": health["model"],
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0.0,
            "max_tokens": 64,
            "stream": True,
        }
        chunks: list[str] = []
        stream_metrics: dict = {}
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=stream_payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                obj = json.loads(raw)
                delta = obj["choices"][0]["delta"].get("content", "")
                if delta:
                    chunks.append(delta)
                if obj.get("inference_metrics"):
                    stream_metrics = obj["inference_metrics"]

        # 2. Continuous batching burst (6 concurrent requests)
        batch_res = (
            await client.post(
                f"{base_url}/v1/benchmark/batch",
                json={"concurrency": 6, "temperature": 0.0},
            )
        ).json()

        # 3. KV Cache ON vs OFF (40 tokens)
        kv_res = (
            await client.post(
                f"{base_url}/v1/benchmark/kv-cache",
                json={"prompt": "How does the KV cache work?", "num_tokens": 40},
            )
        ).json()

        return {
            "name": name,
            "url": base_url,
            "model": health["model"],
            "text": "".join(chunks),
            "ttft_ms": stream_metrics.get("ttft_ms", 0.0),
            "avg_itl_ms": stream_metrics.get("avg_itl_ms", 0.0),
            "single_tps": stream_metrics.get("tokens_per_sec", 0.0),
            "batch_wall_ms": batch_res["wall_time_ms"],
            "batch_tps": batch_res["aggregate_tokens_per_sec"],
            "kv_on_ms": kv_res["cached_total_ms"],
            "kv_off_ms": kv_res["uncached_total_ms"],
            "kv_speedup": kv_res["speedup"],
            "kv_exact": kv_res["outputs_match"],
        }


async def main() -> None:
    servers = DEFAULT_SERVERS
    if len(sys.argv) == 4:
        servers = [
            ("Python (PyTorch)", sys.argv[1]),
            ("C++20 (Native)", sys.argv[2]),
            ("Rust (Axum)", sys.argv[3]),
        ]

    results = []
    for name, url in servers:
        results.append(await benchmark_server(name, url))

    print("\n=== Tri-Language Gemma Inference Benchmark (Same model.safetensors) ===")
    header = (
        f"{'Runtime':<18} | {'TTFT':>8} | {'Avg ITL':>8} | {'1-Req TPS':>10} | "
        f"{'6-Req Batch':>12} | {'KV ON/OFF (40t)':>20}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        kv_col = f"{r['kv_on_ms']:.1f}/{r['kv_off_ms']:.1f}ms ({r['kv_speedup']}x)"
        print(
            f"{r['name']:<18} | {r['ttft_ms']:>6.2f}ms | {r['avg_itl_ms']:>6.2f}ms | "
            f"{r['single_tps']:>8.1f}/s | {r['batch_tps']:>10.1f}/s | {kv_col:>20}"
        )

    texts = {r["text"] for r in results}
    all_kv_exact = all(r["kv_exact"] for r in results)
    print("\nCross-language greedy output match:", len(texts) == 1)
    print("All KV cache ON/OFF exact match:   ", all_kv_exact)
    print("Generated output:\n ", results[0]["text"])


if __name__ == "__main__":
    asyncio.run(main())
