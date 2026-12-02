"""Continuous (Iteration-Level) Batching Engine & Scheduler.

How does continuous batching differ from static batching?
---------------------------------------------------------
In **static batching**, N requests enter a batch together and the GPU/CPU must
keep padding every finished sequence until the *slowest* sequence finishes.

In **continuous (iteration-level) batching** (Orca, vLLM, TGI, SGLang):
1. Scheduling happens at *every decode step* (iteration), not per batch.
2. Incoming requests sit in `waiting_queue` and are admitted as soon as any
   slot opens in `running_batch` (`len(running_batch) < max_batch_size`).
3. Newly admitted requests run **Prefill** (all prompt tokens in parallel,
   populating their KV cache and emitting the first token -> TTFT).
4. All active decoding sequences run a **single batched Decode step** (1 token
   per sequence, each attending over its own variable-length KV cache -> ITL).
5. The moment any sequence hits `<eos>`, a stop string, or `max_tokens`, it is
   evicted immediately, its KV cache is freed, and a queued request takes its
   slot on the very next iteration.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import torch

from gemma_server.config import ServerConfig
from gemma_server.engine.sampler import SamplingParams, SampledToken, sample_next_token
from gemma_server.model.loader import InferenceBackend


@dataclass
class TokenEvent:
    """One streamed unit pushed from the scheduler to an HTTP request handler."""

    token_id: int | None
    text_delta: str
    prob: float = 0.0
    top_candidates: list[dict[str, Any]] = field(default_factory=list)
    step_ms: float = 0.0
    is_prefill: bool = False
    finished: bool = False
    finish_reason: str | None = None
    metrics: dict[str, Any] | None = None


@dataclass
class StepTrace:
    """Telemetry record for a single scheduler iteration (prefill or decode)."""

    step_id: int
    timestamp: float
    phase: str  # "prefill" | "decode"
    batch_size: int
    request_ids: list[str]
    duration_ms: float
    tokens_generated: int
    kv_cache_used_bytes: int
    queue_depth: int


@dataclass
class RequestSummary:
    """Final latency and throughput metrics recorded when a request finishes."""

    request_id: str
    prompt_tokens: int
    completion_tokens: int
    use_kv_cache: bool
    ttft_ms: float
    avg_itl_ms: float
    total_ms: float
    tokens_per_sec: float
    finish_reason: str
    finished_at: float


@dataclass
class InferenceRequest:
    """Full lifecycle state of one in-flight generation request."""

    request_id: str
    prompt_text: str
    prompt_ids: list[int]
    sampling_params: SamplingParams
    use_kv_cache: bool
    output_queue: asyncio.Queue[TokenEvent]
    created_at: float = field(default_factory=time.perf_counter)

    state: str = "waiting"  # waiting | prefill | decoding | finished | cancelled
    kv_cache: Any = None
    generated_ids: list[int] = field(default_factory=list)
    generated_text: str = ""
    finish_reason: str | None = None
    cancelled: bool = False

    admitted_at: float | None = None
    prefill_ms: float = 0.0
    first_token_at: float | None = None
    last_token_at: float | None = None
    finished_at: float | None = None
    itl_ms: list[float] = field(default_factory=list)
    generator: torch.Generator | None = None

    def build_metrics(self) -> dict[str, Any]:
        now = self.finished_at or time.perf_counter()
        total_ms = (now - self.created_at) * 1000.0
        ttft_ms = ((self.first_token_at - self.created_at) * 1000.0) if self.first_token_at else 0.0
        avg_itl_ms = (sum(self.itl_ms) / len(self.itl_ms)) if self.itl_ms else 0.0
        decode_sec = max((now - (self.first_token_at or self.created_at)), 1e-6)
        tok_per_sec = (
            len(self.generated_ids) / max(total_ms / 1000.0, 1e-6)
            if self.generated_ids
            else 0.0
        )
        decode_tok_per_sec = (
            max(len(self.generated_ids) - 1, 0) / decode_sec
            if len(self.generated_ids) > 1
            else tok_per_sec
        )
        return {
            "request_id": self.request_id,
            "prompt_tokens": len(self.prompt_ids),
            "completion_tokens": len(self.generated_ids),
            "total_tokens": len(self.prompt_ids) + len(self.generated_ids),
            "use_kv_cache": self.use_kv_cache,
            "prefill_ms": round(self.prefill_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
            "avg_itl_ms": round(avg_itl_ms, 2),
            "total_ms": round(total_ms, 2),
            "tokens_per_sec": round(tok_per_sec, 2),
            "decode_tokens_per_sec": round(decode_tok_per_sec, 2),
            "finish_reason": self.finish_reason,
        }


class ContinuousBatchingEngine:
    """Async continuous-batching scheduler driving an `InferenceBackend`."""

    def __init__(self, backend: InferenceBackend, config: ServerConfig) -> None:
        self.backend = backend
        self.config = config
        self.max_batch_size = max(1, config.max_batch_size)
        self.poll_sec = max(0.001, config.scheduler_poll_ms / 1000.0)

        self.waiting_queue: deque[InferenceRequest] = deque()
        self.running_batch: list[InferenceRequest] = []

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gemma-engine")
        self._task: asyncio.Task[None] | None = None
        self._wakeup = asyncio.Event()
        self._stopped = False

        # Live telemetry
        self.started_at = time.time()
        self.step_counter = 0
        self.total_requests_served = 0
        self.total_prompt_tokens = 0
        self.total_generated_tokens = 0
        self.recent_steps: deque[StepTrace] = deque(maxlen=80)
        self.completed_requests: deque[RequestSummary] = deque(maxlen=40)
        self._throughput_window: deque[tuple[float, int]] = deque(maxlen=200)

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stopped = False
        self._wakeup = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="continuous-batching-loop")

    async def stop(self) -> None:
        self._stopped = True
        self._wakeup.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self._executor.shutdown(wait=False)

    def submit(
        self,
        prompt_text: str,
        sampling_params: SamplingParams | None = None,
        use_kv_cache: bool = True,
        request_id: str | None = None,
    ) -> InferenceRequest:
        """Enqueue a new inference request and wake the scheduler."""
        params = sampling_params or SamplingParams()
        prompt_ids = self.backend.encode(prompt_text)
        if not prompt_ids:
            prompt_ids = [1]

        gen: torch.Generator | None = None
        if params.seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(params.seed)

        req = InferenceRequest(
            request_id=request_id or f"req-{uuid.uuid4().hex[:8]}",
            prompt_text=prompt_text,
            prompt_ids=prompt_ids,
            sampling_params=params,
            use_kv_cache=use_kv_cache,
            output_queue=asyncio.Queue(),
            generator=gen,
        )
        self.waiting_queue.append(req)
        self._wakeup.set()
        return req

    async def stream_request(self, req: InferenceRequest) -> AsyncIterator[TokenEvent]:
        """Async generator yielding streamed `TokenEvent`s until completion or disconnect."""
        try:
            while True:
                event = await req.output_queue.get()
                yield event
                if event.finished:
                    break
        finally:
            if req.state not in ("finished", "cancelled"):
                req.cancelled = True
                req.state = "cancelled"

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stopped:
            if not self.waiting_queue and not self.running_batch:
                self._wakeup.clear()
                try:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=0.2)
                except asyncio.TimeoutError:
                    continue
                continue

            await self._step(loop)
            # Yield briefly so FastAPI flushes SSE chunks immediately
            await asyncio.sleep(0)

    def _evict_cancelled(self) -> None:
        if self.waiting_queue:
            self.waiting_queue = deque(r for r in self.waiting_queue if not r.cancelled)
        still_running: list[InferenceRequest] = []
        for req in self.running_batch:
            if req.cancelled:
                req.kv_cache = None
                req.state = "cancelled"
            else:
                still_running.append(req)
        self.running_batch = still_running

    def _admit_waiting(self) -> list[InferenceRequest]:
        admitted: list[InferenceRequest] = []
        while self.waiting_queue and len(self.running_batch) < self.max_batch_size:
            req = self.waiting_queue.popleft()
            if req.cancelled:
                continue
            req.admitted_at = time.perf_counter()
            req.state = "prefill"
            if req.use_kv_cache:
                req.kv_cache = self.backend.create_kv_cache()
            self.running_batch.append(req)
            admitted.append(req)
        return admitted

    def _current_kv_bytes(self) -> int:
        return sum(
            self.backend.cache_used_bytes(r.kv_cache)
            for r in self.running_batch
            if r.kv_cache is not None
        )

    def _format_candidates(self, sampled: SampledToken) -> list[dict[str, Any]]:
        return [
            {
                "token_id": tid,
                "token": self.backend.token_label(tid),
                "prob": round(prob, 4),
            }
            for tid, prob in sampled.top_candidates
        ]

    def _apply_sampled_token(
        self,
        req: InferenceRequest,
        sampled: SampledToken,
        step_ms: float,
        is_prefill: bool,
    ) -> bool:
        """Update request state with a newly sampled token and emit an SSE event.

        Returns True if the request has finished and should be evicted.
        """
        now = time.perf_counter()
        if is_prefill:
            req.first_token_at = now
            req.prefill_ms = step_ms
        else:
            if req.last_token_at is not None:
                req.itl_ms.append((now - req.last_token_at) * 1000.0)
        req.last_token_at = now

        token_id = sampled.token_id
        is_eos = token_id in self.backend.stop_token_ids

        text_delta = "" if is_eos else self.backend.decode_token(token_id)
        if not is_eos:
            req.generated_ids.append(token_id)
            req.generated_text += text_delta
            self.total_generated_tokens += 1

        # Check stop conditions
        finish_reason: str | None = None
        if is_eos:
            finish_reason = "stop"
        elif req.sampling_params.stop and any(
            s and s in req.generated_text for s in req.sampling_params.stop
        ):
            finish_reason = "stop"
        elif len(req.generated_ids) >= req.sampling_params.max_tokens:
            finish_reason = "length"
        elif len(req.prompt_ids) + len(req.generated_ids) >= self.backend.metadata.max_seq_len - 1:
            finish_reason = "length"

        candidates = self._format_candidates(sampled)

        if finish_reason is not None:
            req.finish_reason = finish_reason
            req.finished_at = now
            req.state = "finished"
            metrics = req.build_metrics()

            if text_delta:
                req.output_queue.put_nowait(
                    TokenEvent(
                        token_id=token_id,
                        text_delta=text_delta,
                        prob=round(sampled.prob, 4),
                        top_candidates=candidates,
                        step_ms=round(step_ms, 2),
                        is_prefill=is_prefill,
                        finished=False,
                    )
                )
            req.output_queue.put_nowait(
                TokenEvent(
                    token_id=None,
                    text_delta="",
                    finished=True,
                    finish_reason=finish_reason,
                    metrics=metrics,
                )
            )
            self._record_completion(req, metrics)
            return True

        req.output_queue.put_nowait(
            TokenEvent(
                token_id=token_id,
                text_delta=text_delta,
                prob=round(sampled.prob, 4),
                top_candidates=candidates,
                step_ms=round(step_ms, 2),
                is_prefill=is_prefill,
                finished=False,
            )
        )
        req.state = "decoding"
        return False

    def _record_completion(self, req: InferenceRequest, metrics: dict[str, Any]) -> None:
        self.total_requests_served += 1
        self.completed_requests.append(
            RequestSummary(
                request_id=req.request_id,
                prompt_tokens=metrics["prompt_tokens"],
                completion_tokens=metrics["completion_tokens"],
                use_kv_cache=req.use_kv_cache,
                ttft_ms=metrics["ttft_ms"],
                avg_itl_ms=metrics["avg_itl_ms"],
                total_ms=metrics["total_ms"],
                tokens_per_sec=metrics["tokens_per_sec"],
                finish_reason=req.finish_reason or "stop",
                finished_at=time.time(),
            )
        )

    async def _step(self, loop: asyncio.AbstractEventLoop) -> None:
        self._evict_cancelled()
        newly_admitted = self._admit_waiting()

        # 1. PREFILL phase for newly admitted requests
        for req in newly_admitted:
            if req.cancelled:
                continue
            t0 = time.perf_counter()
            logits = await loop.run_in_executor(
                self._executor,
                self.backend.prefill,
                req.prompt_ids,
                req.kv_cache if req.use_kv_cache else None,
            )
            step_ms = (time.perf_counter() - t0) * 1000.0
            self.total_prompt_tokens += len(req.prompt_ids)

            sampled = sample_next_token(
                logits,
                req.sampling_params,
                generated_ids=req.generated_ids,
                generator=req.generator,
            )
            done = self._apply_sampled_token(req, sampled, step_ms=step_ms, is_prefill=True)
            self.step_counter += 1
            self._throughput_window.append((time.time(), 1))
            self.recent_steps.append(
                StepTrace(
                    step_id=self.step_counter,
                    timestamp=time.time(),
                    phase="prefill",
                    batch_size=1,
                    request_ids=[req.request_id],
                    duration_ms=round(step_ms, 2),
                    tokens_generated=1,
                    kv_cache_used_bytes=self._current_kv_bytes(),
                    queue_depth=len(self.waiting_queue),
                )
            )
            if done:
                req.kv_cache = None
                self.running_batch = [r for r in self.running_batch if r.request_id != req.request_id]

        # 2. BATCHED DECODE phase for all active decoding requests
        self._evict_cancelled()
        decoding_reqs = [r for r in self.running_batch if r.state == "decoding"]
        if not decoding_reqs:
            return

        cached_reqs = [r for r in decoding_reqs if r.use_kv_cache]
        uncached_reqs = [r for r in decoding_reqs if not r.use_kv_cache]

        t0 = time.perf_counter()
        logits_by_id: dict[str, torch.Tensor] = {}

        if cached_reqs:
            token_ids = [r.generated_ids[-1] for r in cached_reqs]
            positions = [len(r.prompt_ids) + len(r.generated_ids) - 1 for r in cached_reqs]
            kv_caches = [r.kv_cache for r in cached_reqs]
            batch_logits = await loop.run_in_executor(
                self._executor,
                self.backend.decode_batch,
                token_ids,
                positions,
                kv_caches,
            )
            for idx, r in enumerate(cached_reqs):
                logits_by_id[r.request_id] = batch_logits[idx]

        for r in uncached_reqs:
            full_ids = r.prompt_ids + r.generated_ids
            logits_by_id[r.request_id] = await loop.run_in_executor(
                self._executor,
                self.backend.forward_no_cache,
                full_ids,
            )

        step_ms = (time.perf_counter() - t0) * 1000.0
        finished_ids: set[str] = set()

        for r in decoding_reqs:
            sampled = sample_next_token(
                logits_by_id[r.request_id],
                r.sampling_params,
                generated_ids=r.generated_ids,
                generator=r.generator,
            )
            if self._apply_sampled_token(r, sampled, step_ms=step_ms, is_prefill=False):
                finished_ids.add(r.request_id)

        self.step_counter += 1
        self._throughput_window.append((time.time(), len(decoding_reqs)))
        self.recent_steps.append(
            StepTrace(
                step_id=self.step_counter,
                timestamp=time.time(),
                phase="decode",
                batch_size=len(decoding_reqs),
                request_ids=[r.request_id for r in decoding_reqs],
                duration_ms=round(step_ms, 2),
                tokens_generated=len(decoding_reqs),
                kv_cache_used_bytes=self._current_kv_bytes(),
                queue_depth=len(self.waiting_queue),
            )
        )

        # Immediately evict finished sequences and free their KV caches!
        if finished_ids:
            next_batch: list[InferenceRequest] = []
            for r in self.running_batch:
                if r.request_id in finished_ids:
                    r.kv_cache = None
                else:
                    next_batch.append(r)
            self.running_batch = next_batch

    async def benchmark_kv_cache(self, prompt_text: str, num_tokens: int = 40) -> dict[str, Any]:
        """Run a side-by-side greedy benchmark comparing KV Cache ON vs OFF."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._benchmark_kv_cache_sync, prompt_text, num_tokens
        )

    def _benchmark_kv_cache_sync(self, prompt_text: str, num_tokens: int) -> dict[str, Any]:
        prompt_ids = self.backend.encode(prompt_text)
        num_tokens = max(4, min(num_tokens, self.backend.metadata.max_seq_len - len(prompt_ids) - 2))
        greedy = SamplingParams(max_tokens=num_tokens, temperature=0.0, repetition_penalty=1.0)

        # --- Path A: WITH KV CACHE ---
        cache = self.backend.create_kv_cache()
        cached_ids: list[int] = []
        cached_step_ms: list[float] = []

        t0 = time.perf_counter()
        logits = self.backend.prefill(prompt_ids, cache)
        cached_step_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))
        next_tok = sample_next_token(logits, greedy).token_id
        cached_ids.append(next_tok)

        for _ in range(num_tokens - 1):
            pos = len(prompt_ids) + len(cached_ids) - 1
            t_step = time.perf_counter()
            step_logits = self.backend.decode_batch([cached_ids[-1]], [pos], [cache])[0]
            cached_step_ms.append(round((time.perf_counter() - t_step) * 1000.0, 3))
            cached_ids.append(sample_next_token(step_logits, greedy).token_id)

        kv_bytes_used = self.backend.cache_used_bytes(cache)
        kv_bytes_alloc = self.backend.cache_allocated_bytes(cache)

        # --- Path B: WITHOUT KV CACHE (recompute full sequence every step) ---
        uncached_ids: list[int] = []
        uncached_step_ms: list[float] = []

        t0 = time.perf_counter()
        logits = self.backend.forward_no_cache(prompt_ids)
        uncached_step_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))
        uncached_ids.append(sample_next_token(logits, greedy).token_id)

        for _ in range(num_tokens - 1):
            t_step = time.perf_counter()
            step_logits = self.backend.forward_no_cache(prompt_ids + uncached_ids)
            uncached_step_ms.append(round((time.perf_counter() - t_step) * 1000.0, 3))
            uncached_ids.append(sample_next_token(step_logits, greedy).token_id)

        cached_total = sum(cached_step_ms)
        uncached_total = sum(uncached_step_ms)
        meta = self.backend.metadata

        return {
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": num_tokens,
            "outputs_match": cached_ids == uncached_ids,
            "generated_text": self.backend.decode(cached_ids),
            "cached_step_ms": cached_step_ms,
            "uncached_step_ms": uncached_step_ms,
            "cached_total_ms": round(cached_total, 2),
            "uncached_total_ms": round(uncached_total, 2),
            "speedup": round(uncached_total / max(cached_total, 1e-6), 2),
            "kv_cache": {
                "used_bytes": kv_bytes_used,
                "allocated_bytes": kv_bytes_alloc,
                "used_kb": round(kv_bytes_used / 1024.0, 2),
                "formula": (
                    f"2 x {meta.num_layers} layers x {meta.num_kv_heads} kv_heads "
                    f"x {meta.head_dim} head_dim x {len(prompt_ids) + num_tokens - 1} tokens"
                ),
            },
        }

    def get_metrics(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of scheduler state & telemetry."""
        now = time.time()
        # Rolling 10-second throughput
        recent = [(ts, n) for ts, n in self._throughput_window if now - ts <= 10.0]
        if len(recent) >= 2:
            span = max(recent[-1][0] - recent[0][0], 0.05)
            rolling_tps = sum(n for _, n in recent) / span
        else:
            rolling_tps = 0.0

        active_slots = [
            {
                "request_id": r.request_id,
                "state": r.state,
                "prompt_tokens": len(r.prompt_ids),
                "generated_tokens": len(r.generated_ids),
                "max_tokens": r.sampling_params.max_tokens,
                "use_kv_cache": r.use_kv_cache,
                "kv_cache_kb": round(self.backend.cache_used_bytes(r.kv_cache) / 1024.0, 2),
            }
            for r in self.running_batch
        ]

        queued_items = [
            {
                "request_id": r.request_id,
                "prompt_tokens": len(r.prompt_ids),
                "max_tokens": r.sampling_params.max_tokens,
                "wait_ms": round((time.perf_counter() - r.created_at) * 1000.0, 1),
            }
            for r in self.waiting_queue
        ]

        completed = list(self.completed_requests)
        avg_ttft = (
            sum(c.ttft_ms for c in completed) / len(completed) if completed else 0.0
        )
        avg_itl = (
            sum(c.avg_itl_ms for c in completed) / len(completed) if completed else 0.0
        )

        kv_used_bytes = self._current_kv_bytes()
        kv_alloc_bytes = sum(
            self.backend.cache_allocated_bytes(r.kv_cache)
            for r in self.running_batch
            if r.kv_cache is not None
        )

        meta = self.backend.metadata
        return {
            "model": {
                "name": meta.model_name,
                "mode": meta.mode,
                "device": meta.device,
                "dtype": meta.dtype,
                "parameter_count": meta.parameter_count,
                "vocab_size": meta.vocab_size,
                "num_layers": meta.num_layers,
                "hidden_size": meta.hidden_size,
                "num_attention_heads": meta.num_attention_heads,
                "num_kv_heads": meta.num_kv_heads,
                "head_dim": meta.head_dim,
                "max_seq_len": meta.max_seq_len,
            },
            "scheduler": {
                "max_batch_size": self.max_batch_size,
                "active_batch_size": len(self.running_batch),
                "queue_depth": len(self.waiting_queue),
                "utilization_pct": round((len(self.running_batch) / self.max_batch_size) * 100.0, 1),
                "total_steps": self.step_counter,
                "active_slots": active_slots,
                "waiting_queue": queued_items,
            },
            "kv_cache": {
                "used_bytes": kv_used_bytes,
                "allocated_bytes": kv_alloc_bytes,
                "used_kb": round(kv_used_bytes / 1024.0, 2),
                "allocated_kb": round(kv_alloc_bytes / 1024.0, 2),
            },
            "totals": {
                "uptime_sec": round(now - self.started_at, 1),
                "requests_served": self.total_requests_served,
                "prompt_tokens": self.total_prompt_tokens,
                "generated_tokens": self.total_generated_tokens,
                "rolling_tokens_per_sec": round(rolling_tps, 2),
                "avg_ttft_ms": round(avg_ttft, 2),
                "avg_itl_ms": round(avg_itl, 2),
            },
            "recent_steps": [
                {
                    "step_id": s.step_id,
                    "phase": s.phase,
                    "batch_size": s.batch_size,
                    "request_ids": s.request_ids,
                    "duration_ms": s.duration_ms,
                    "tokens_generated": s.tokens_generated,
                    "kv_cache_kb": round(s.kv_cache_used_bytes / 1024.0, 2),
                    "queue_depth": s.queue_depth,
                }
                for s in list(self.recent_steps)[-32:]
            ],
            "recent_requests": [
                {
                    "request_id": c.request_id,
                    "prompt_tokens": c.prompt_tokens,
                    "completion_tokens": c.completion_tokens,
                    "use_kv_cache": c.use_kv_cache,
                    "ttft_ms": c.ttft_ms,
                    "avg_itl_ms": c.avg_itl_ms,
                    "total_ms": c.total_ms,
                    "tokens_per_sec": c.tokens_per_sec,
                    "finish_reason": c.finish_reason,
                }
                for c in list(self.completed_requests)[-12:]
            ],
        }
