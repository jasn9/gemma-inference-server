"""OpenAI-compatible FastAPI server with SSE streaming & Inference Lab UI."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from gemma_server.api.schemas import (
    BatchBenchmarkRequest,
    ChatCompletionRequest,
    CompletionRequest,
    KVBenchmarkRequest,
    TokenizeRequest,
)
from gemma_server.config import ServerConfig
from gemma_server.engine.sampler import SamplingParams
from gemma_server.engine.scheduler import ContinuousBatchingEngine, InferenceRequest
from gemma_server.model.loader import InferenceBackend, load_backend

WEB_DIR = Path(__file__).resolve().parents[4] / "web"

DEFAULT_BATCH_PROMPTS = [
    ("What is prefill vs decode in LLM inference?", 48),
    ("How does the KV cache work?", 24),
    ("What is continuous batching?", 56),
    ("What is Grouped-Query Attention in Gemma?", 20),
    ("How do temperature, top-k, and top-p sampling work?", 44),
    ("What is TTFT and ITL?", 18),
    ("What makes the Gemma architecture distinctive?", 36),
    ("How does streaming SSE work in an LLM server?", 28),
]


def _normalize_stop(stop: list[str] | str | None) -> tuple[str, ...]:
    if stop is None:
        return ()
    if isinstance(stop, str):
        return (stop,) if stop else ()
    return tuple(s for s in stop if s)


def create_app(
    config: ServerConfig | None = None,
    backend: InferenceBackend | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application and continuous batching engine."""
    cfg = config or ServerConfig.from_env()
    resolved_backend = backend or load_backend(cfg)
    engine = ContinuousBatchingEngine(resolved_backend, cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(
        title="Gemma LLM Inference Server",
        description="Educational OpenAI-compatible LLM serving engine with prefill, KV-cached decode, sampling, continuous batching, and SSE streaming.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.backend = resolved_backend
    app.state.engine = engine

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_playground():
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            return {"status": "ok", "message": "Gemma Inference Server running. See /docs."}
        return FileResponse(index_path)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        meta = resolved_backend.metadata
        return {
            "status": "ok",
            "model": meta.model_name,
            "mode": meta.mode,
            "device": meta.device,
            "dtype": meta.dtype,
            "max_batch_size": engine.max_batch_size,
            "active_batch_size": len(engine.running_batch),
            "queue_depth": len(engine.waiting_queue),
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        meta = resolved_backend.metadata
        return {
            "object": "list",
            "data": [
                {
                    "id": meta.model_name,
                    "object": "model",
                    "created": int(engine.started_at),
                    "owned_by": "gemma-inference-server",
                    "metadata": {
                        "mode": meta.mode,
                        "parameter_count": meta.parameter_count,
                        "num_layers": meta.num_layers,
                        "hidden_size": meta.hidden_size,
                        "num_attention_heads": meta.num_attention_heads,
                        "num_kv_heads": meta.num_kv_heads,
                        "max_seq_len": meta.max_seq_len,
                    },
                }
            ],
        }

    @app.post("/v1/debug/tokenize")
    async def debug_tokenize(payload: TokenizeRequest) -> dict[str, Any]:
        """Inspect exact Gemma chat template formatting and token IDs."""
        if payload.messages is not None:
            formatted = resolved_backend.format_chat([m.model_dump() for m in payload.messages])
        elif payload.text is not None:
            formatted = payload.text
        else:
            raise HTTPException(status_code=400, detail="Provide either 'messages' or 'text'.")

        token_ids = resolved_backend.encode(formatted)
        return {
            "formatted_prompt": formatted,
            "token_count": len(token_ids),
            "tokens": [
                {"index": i, "id": tid, "text": resolved_backend.token_label(tid)}
                for i, tid in enumerate(token_ids)
            ],
        }

    async def _collect_non_streaming(req: InferenceRequest) -> tuple[str, str, dict[str, Any], list[dict[str, Any]]]:
        chunks: list[str] = []
        token_details: list[dict[str, Any]] = []
        finish_reason = "stop"
        metrics: dict[str, Any] = {}
        async for ev in engine.stream_request(req):
            if ev.finished:
                finish_reason = ev.finish_reason or "stop"
                metrics = ev.metrics or req.build_metrics()
                break
            chunks.append(ev.text_delta)
            token_details.append(
                {
                    "token_id": ev.token_id,
                    "text": ev.text_delta,
                    "prob": ev.prob,
                    "step_ms": ev.step_ms,
                    "phase": "prefill" if ev.is_prefill else "decode",
                    "top_candidates": ev.top_candidates,
                }
            )
        return "".join(chunks), finish_reason, metrics, token_details

    async def _stream_chat_sse(
        req: InferenceRequest,
        completion_id: str,
        created_ts: int,
        include_token_details: bool,
    ) -> AsyncIterator[str]:
        model_name = resolved_backend.metadata.model_name
        # Initial role chunk (OpenAI SSE convention)
        first_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(first_chunk)}\n\n"

        async for ev in engine.stream_request(req):
            if ev.finished:
                final_chunk: dict[str, Any] = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": ev.finish_reason or "stop"}],
                    "usage": {
                        "prompt_tokens": (ev.metrics or {}).get("prompt_tokens", len(req.prompt_ids)),
                        "completion_tokens": (ev.metrics or {}).get("completion_tokens", len(req.generated_ids)),
                        "total_tokens": (ev.metrics or {}).get(
                            "total_tokens", len(req.prompt_ids) + len(req.generated_ids)
                        ),
                    },
                    "inference_metrics": ev.metrics,
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"
                return

            chunk: dict[str, Any] = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": ev.text_delta},
                        "finish_reason": None,
                    }
                ],
            }
            if include_token_details:
                chunk["token_detail"] = {
                    "token_id": ev.token_id,
                    "text": ev.text_delta,
                    "prob": ev.prob,
                    "step_ms": ev.step_ms,
                    "phase": "prefill" if ev.is_prefill else "decode",
                    "top_candidates": ev.top_candidates,
                }
            yield f"data: {json.dumps(chunk)}\n\n"

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest):
        if not body.messages:
            raise HTTPException(status_code=400, detail="messages must be a non-empty list.")

        prompt_text = resolved_backend.format_chat([m.model_dump() for m in body.messages])
        params = SamplingParams(
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            top_p=body.top_p,
            top_k=body.top_k,
            repetition_penalty=body.repetition_penalty,
            stop=_normalize_stop(body.stop),
            seed=body.seed,
        )
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:10]}"
        created_ts = int(time.time())
        req = engine.submit(
            prompt_text=prompt_text,
            sampling_params=params,
            use_kv_cache=body.use_kv_cache,
            request_id=completion_id,
        )

        if body.stream:
            return StreamingResponse(
                _stream_chat_sse(req, completion_id, created_ts, body.include_token_details),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        text, finish_reason, metrics, token_details = await _collect_non_streaming(req)
        response: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created_ts,
            "model": resolved_backend.metadata.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": metrics.get("prompt_tokens", len(req.prompt_ids)),
                "completion_tokens": metrics.get("completion_tokens", len(req.generated_ids)),
                "total_tokens": metrics.get("total_tokens", len(req.prompt_ids) + len(req.generated_ids)),
            },
            "inference_metrics": metrics,
        }
        if body.include_token_details:
            response["token_details"] = token_details
        return response

    async def _stream_completion_sse(
        req: InferenceRequest,
        completion_id: str,
        created_ts: int,
    ) -> AsyncIterator[str]:
        model_name = resolved_backend.metadata.model_name
        async for ev in engine.stream_request(req):
            if ev.finished:
                final_chunk = {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created_ts,
                    "model": model_name,
                    "choices": [{"index": 0, "text": "", "finish_reason": ev.finish_reason or "stop"}],
                    "inference_metrics": ev.metrics,
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"
                return

            chunk = {
                "id": completion_id,
                "object": "text_completion",
                "created": created_ts,
                "model": model_name,
                "choices": [{"index": 0, "text": ev.text_delta, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

    @app.post("/v1/completions")
    async def text_completions(body: CompletionRequest):
        params = SamplingParams(
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            top_p=body.top_p,
            top_k=body.top_k,
            repetition_penalty=body.repetition_penalty,
            stop=_normalize_stop(body.stop),
            seed=body.seed,
        )
        completion_id = f"cmpl-{uuid.uuid4().hex[:10]}"
        created_ts = int(time.time())
        req = engine.submit(
            prompt_text=body.prompt,
            sampling_params=params,
            use_kv_cache=body.use_kv_cache,
            request_id=completion_id,
        )

        if body.stream:
            return StreamingResponse(
                _stream_completion_sse(req, completion_id, created_ts),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            )

        text, finish_reason, metrics, _ = await _collect_non_streaming(req)
        return {
            "id": completion_id,
            "object": "text_completion",
            "created": created_ts,
            "model": resolved_backend.metadata.model_name,
            "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": metrics.get("prompt_tokens", len(req.prompt_ids)),
                "completion_tokens": metrics.get("completion_tokens", len(req.generated_ids)),
                "total_tokens": metrics.get("total_tokens", len(req.prompt_ids) + len(req.generated_ids)),
            },
            "inference_metrics": metrics,
        }

    @app.get("/v1/engine/metrics")
    async def engine_metrics() -> dict[str, Any]:
        return engine.get_metrics()

    @app.post("/v1/benchmark/kv-cache")
    async def benchmark_kv_cache(body: KVBenchmarkRequest) -> dict[str, Any]:
        formatted = resolved_backend.format_chat([{"role": "user", "content": body.prompt}])
        return await engine.benchmark_kv_cache(formatted, num_tokens=body.num_tokens)

    @app.post("/v1/benchmark/batch")
    async def benchmark_continuous_batch(body: BatchBenchmarkRequest) -> dict[str, Any]:
        """Fire N concurrent requests of varying lengths into the continuous batching queue."""
        if body.items:
            workload = [(item.prompt, item.max_tokens) for item in body.items]
        else:
            workload = [
                DEFAULT_BATCH_PROMPTS[i % len(DEFAULT_BATCH_PROMPTS)]
                for i in range(body.concurrency)
            ]

        batch_t0 = time.perf_counter()
        step_before = engine.step_counter
        requests: list[tuple[str, int, InferenceRequest]] = []

        for idx, (prompt, max_tok) in enumerate(workload):
            formatted = resolved_backend.format_chat([{"role": "user", "content": prompt}])
            req = engine.submit(
                prompt_text=formatted,
                sampling_params=SamplingParams(
                    max_tokens=max_tok,
                    temperature=body.temperature,
                    top_p=0.9,
                    top_k=40,
                ),
                use_kv_cache=True,
                request_id=f"batch-{idx + 1:02d}",
            )
            requests.append((prompt, max_tok, req))

        async def _consume(prompt: str, max_tok: int, req: InferenceRequest) -> dict[str, Any]:
            text, finish_reason, metrics, _ = await _collect_non_streaming(req)
            return {
                "request_id": req.request_id,
                "prompt": prompt,
                "target_max_tokens": max_tok,
                "output_preview": text[:160],
                "finish_reason": finish_reason,
                "admitted_offset_ms": round(((req.admitted_at or batch_t0) - batch_t0) * 1000.0, 2),
                "first_token_offset_ms": round(((req.first_token_at or batch_t0) - batch_t0) * 1000.0, 2),
                "finished_offset_ms": round(((req.finished_at or time.perf_counter()) - batch_t0) * 1000.0, 2),
                "metrics": metrics,
            }

        results = await asyncio.gather(*[_consume(p, m, r) for p, m, r in requests])
        wall_ms = (time.perf_counter() - batch_t0) * 1000.0
        total_completion_tokens = sum(r["metrics"]["completion_tokens"] for r in results)
        aggregate_tps = total_completion_tokens / max(wall_ms / 1000.0, 1e-6)

        steps_trace = [
            {
                "step_id": s.step_id,
                "phase": s.phase,
                "batch_size": s.batch_size,
                "request_ids": s.request_ids,
                "duration_ms": s.duration_ms,
                "queue_depth": s.queue_depth,
            }
            for s in engine.recent_steps
            if s.step_id > step_before
        ]

        return {
            "concurrency": len(workload),
            "max_batch_size": engine.max_batch_size,
            "wall_time_ms": round(wall_ms, 2),
            "total_completion_tokens": total_completion_tokens,
            "aggregate_tokens_per_sec": round(aggregate_tps, 2),
            "requests": results,
            "scheduler_trace": steps_trace,
        }

    return app
