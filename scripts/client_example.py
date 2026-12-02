#!/usr/bin/env python3
"""Example client demonstrating SSE streaming, continuous batching, and KV benchmarks."""

from __future__ import annotations

import asyncio
import json
import sys
import httpx

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


async def demo_streaming_chat(client: httpx.AsyncClient) -> None:
    print("\n=== 1. OpenAI-Compatible Streaming SSE (/v1/chat/completions) ===")
    payload = {
        "model": "tiny-gemma-from-scratch",
        "messages": [{"role": "user", "content": "What is prefill vs decode in LLM inference?"}],
        "temperature": 0.2,
        "max_tokens": 72,
        "stream": True,
    }
    async with client.stream("POST", f"{BASE_URL}/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        metrics = None
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta:
                print(delta, end="", flush=True)
            if chunk.get("inference_metrics"):
                metrics = chunk["inference_metrics"]
    print("\nMetrics:", json.dumps(metrics, indent=2))


async def demo_concurrent_batch(client: httpx.AsyncClient) -> None:
    print("\n=== 2. Continuous Batching Burst (6 concurrent requests) ===")
    resp = await client.post(
        f"{BASE_URL}/v1/benchmark/batch",
        json={"concurrency": 6, "temperature": 0.2},
    )
    resp.raise_for_status()
    data = resp.json()
    print(
        f"Served {data['concurrency']} requests across {data['max_batch_size']} batch slots "
        f"in {data['wall_time_ms']} ms ({data['aggregate_tokens_per_sec']} tok/s aggregate)"
    )
    for req in data["requests"]:
        print(
            f"  {req['request_id']}: queued={req['admitted_offset_ms']}ms | "
            f"ttft={req['metrics']['ttft_ms']}ms | total={req['finished_offset_ms']}ms | "
            f"tokens={req['metrics']['completion_tokens']}"
        )


async def demo_kv_cache_benchmark(client: httpx.AsyncClient) -> None:
    print("\n=== 3. KV Cache ON vs OFF Benchmark ===")
    resp = await client.post(
        f"{BASE_URL}/v1/benchmark/kv-cache",
        json={"prompt": "How does the KV cache work?", "num_tokens": 36},
    )
    resp.raise_for_status()
    data = resp.json()
    print(
        f"KV ON: {data['cached_total_ms']} ms | KV OFF: {data['uncached_total_ms']} ms | "
        f"Speedup: {data['speedup']}x | Exact match: {data['outputs_match']}"
    )
    print(f"KV Memory: {data['kv_cache']['formula']} = {data['kv_cache']['used_kb']} KB")


async def main() -> None:
    async with httpx.AsyncClient(timeout=60.0) as client:
        health = (await client.get(f"{BASE_URL}/health")).json()
        print("Connected to server:", health)
        await demo_streaming_chat(client)
        await demo_concurrent_batch(client)
        await demo_kv_cache_benchmark(client)


if __name__ == "__main__":
    asyncio.run(main())
