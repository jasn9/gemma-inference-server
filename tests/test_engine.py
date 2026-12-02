"""Unit and integration tests for the Gemma LLM Inference Server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from gemma_server.api.server import create_app
from gemma_server.config import GemmaArchConfig, ServerConfig
from gemma_server.engine.kv_cache import SequenceKVCache
from gemma_server.engine.sampler import SamplingParams, sample_next_token
from gemma_server.engine.scheduler import ContinuousBatchingEngine
from gemma_server.model.gemma import GemmaForCausalLM
from gemma_server.model.loader import TinyGemmaBackend


def test_kv_cache_matches_full_forward_pass():
    """Prefill + incremental KV-cached decode must match full uncached forward pass."""
    torch.manual_seed(0)
    cfg = GemmaArchConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    model = GemmaForCausalLM(cfg).eval()

    prompt = [1, 7, 12, 5, 19]
    extra_tokens = [23, 8, 31, 4]
    full_seq = prompt + extra_tokens

    with torch.inference_mode():
        # Ground truth: single uncached pass over the entire sequence
        full_input = torch.tensor([full_seq], dtype=torch.long)
        full_logits = model(full_input)  # [1, len(full_seq), vocab]

        # KV-cached path: prefill prompt, then decode one token at a time
        cache = SequenceKVCache(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_seq_len=64,
        )
        prefill_ids = torch.tensor([prompt], dtype=torch.long)
        prefill_pos = torch.arange(len(prompt)).unsqueeze(0)
        prefill_logits = model(prefill_ids, positions=prefill_pos, kv_caches=[cache])

        assert torch.allclose(
            prefill_logits[0, -1],
            full_logits[0, len(prompt) - 1],
            atol=1e-4,
        )

        for step, tok in enumerate(extra_tokens):
            pos = len(prompt) + step
            step_in = torch.tensor([[tok]], dtype=torch.long)
            step_pos = torch.tensor([[pos]], dtype=torch.long)
            step_logits = model(step_in, positions=step_pos, kv_caches=[cache])
            assert torch.allclose(
                step_logits[0, 0],
                full_logits[0, pos],
                atol=1e-4,
            )


def test_ragged_batched_decode_matches_individual_sequences():
    """Batched decode with two sequences at different prefix lengths must match solo passes."""
    torch.manual_seed(7)
    cfg = GemmaArchConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    model = GemmaForCausalLM(cfg).eval()

    seq_a = [1, 5, 9, 14]
    seq_b = [1, 20, 3, 8, 17, 22, 11]
    next_a, next_b = 30, 41

    with torch.inference_mode():
        cache_a = SequenceKVCache(2, 2, 8, 64)
        cache_b = SequenceKVCache(2, 2, 8, 64)

        model(torch.tensor([seq_a]), positions=torch.arange(len(seq_a)).unsqueeze(0), kv_caches=[cache_a])
        model(torch.tensor([seq_b]), positions=torch.arange(len(seq_b)).unsqueeze(0), kv_caches=[cache_b])

        # Batched decode step with ragged prefix lengths (4 vs 7)!
        batch_in = torch.tensor([[next_a], [next_b]], dtype=torch.long)
        batch_pos = torch.tensor([[len(seq_a)], [len(seq_b)]], dtype=torch.long)
        batch_logits = model(batch_in, positions=batch_pos, kv_caches=[cache_a, cache_b])

        ref_a = model(torch.tensor([seq_a + [next_a]]))[0, -1]
        ref_b = model(torch.tensor([seq_b + [next_b]]))[0, -1]

        assert torch.allclose(batch_logits[0, 0], ref_a, atol=1e-4)
        assert torch.allclose(batch_logits[1, 0], ref_b, atol=1e-4)


def test_sampling_strategies():
    logits = torch.tensor([0.1, 2.5, 1.0, 5.0, -1.0, 3.2])

    # Greedy picks argmax (index 3) deterministically
    greedy = sample_next_token(logits, SamplingParams(temperature=0.0))
    assert greedy.token_id == 3

    # Top-k=1 also forces index 3 even with temperature > 0
    gen = torch.Generator().manual_seed(123)
    top1 = sample_next_token(logits, SamplingParams(temperature=1.0, top_k=1, top_p=1.0), generator=gen)
    assert top1.token_id == 3

    # Repetition penalty reduces logit of previously generated token
    penalized = sample_next_token(
        logits,
        SamplingParams(temperature=0.0, repetition_penalty=2.0),
        generated_ids=[3],
    )
    # 5.0 / 2.0 = 2.5 < 3.2 (index 5)
    assert penalized.token_id == 5


@pytest.fixture(scope="module")
def server_client(tmp_path_factory):
    from gemma_server.config import DEFAULT_TINY_CHECKPOINT_DIR

    ckpt_dir = (
        DEFAULT_TINY_CHECKPOINT_DIR
        if (DEFAULT_TINY_CHECKPOINT_DIR / "model.safetensors").exists()
        else tmp_path_factory.mktemp("tiny_ckpt")
    )
    cfg = ServerConfig(
        mode="tiny-gemma",
        tiny_checkpoint_dir=ckpt_dir,
        max_batch_size=3,
        max_seq_len=256,
    )
    backend = TinyGemmaBackend(cfg)
    app = create_app(cfg, backend=backend)
    with TestClient(app) as client:
        yield client


def test_health_and_models(server_client: TestClient):
    r = server_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["mode"] == "tiny-gemma"

    models = server_client.get("/v1/models").json()
    assert models["object"] == "list"
    assert len(models["data"]) == 1


def test_chat_completions_non_streaming_and_streaming(server_client: TestClient):
    payload = {
        "model": "tiny-gemma-from-scratch",
        "messages": [{"role": "user", "content": "What is prefill vs decode in LLM inference?"}],
        "temperature": 0.0,
        "max_tokens": 32,
        "stream": False,
        "include_token_details": True,
    }
    resp = server_client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    text_non_stream = data["choices"][0]["message"]["content"]
    assert len(text_non_stream) > 10
    assert data["usage"]["completion_tokens"] > 0
    assert data["inference_metrics"]["ttft_ms"] >= 0
    assert len(data["token_details"]) > 0

    # Streaming SSE should produce the exact same greedy text!
    payload["stream"] = True
    with server_client.stream("POST", "/v1/chat/completions", json=payload) as stream_resp:
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        collected = []
        saw_done = False
        for line in stream_resp.iter_lines():
            if not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(raw)
            delta = chunk["choices"][0]["delta"].get("content", "")
            collected.append(delta)

    assert saw_done
    assert "".join(collected) == text_non_stream


def test_kv_cache_and_continuous_batch_benchmarks(server_client: TestClient):
    kv_res = server_client.post(
        "/v1/benchmark/kv-cache",
        json={"prompt": "How does the KV cache work?", "num_tokens": 20},
    )
    assert kv_res.status_code == 200
    kv_data = kv_res.json()
    assert kv_data["outputs_match"] is True
    assert len(kv_data["cached_step_ms"]) == 20
    assert len(kv_data["uncached_step_ms"]) == 20

    batch_res = server_client.post(
        "/v1/benchmark/batch",
        json={"concurrency": 5, "temperature": 0.0},
    )
    assert batch_res.status_code == 200
    batch_data = batch_res.json()
    assert batch_data["concurrency"] == 5
    assert len(batch_data["requests"]) == 5
    # Verify batch scheduler actually batched multiple sequences together
    decode_steps = [s for s in batch_data["scheduler_trace"] if s["phase"] == "decode"]
    assert any(s["batch_size"] >= 2 for s in decode_steps)
