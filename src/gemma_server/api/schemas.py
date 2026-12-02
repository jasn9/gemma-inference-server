"""Pydantic schemas for OpenAI-compatible chat/completions and educational lab endpoints."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "tiny-gemma-from-scratch"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=96, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=50000)
    repetition_penalty: float = Field(default=1.08, ge=0.5, le=2.0)
    stream: bool = False
    stop: list[str] | str | None = None
    seed: int | None = None
    # Educational inference toggles
    use_kv_cache: bool = True
    include_token_details: bool = False


class CompletionRequest(BaseModel):
    model: str = "tiny-gemma-from-scratch"
    prompt: str
    max_tokens: int = Field(default=96, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=50000)
    repetition_penalty: float = Field(default=1.08, ge=0.5, le=2.0)
    stream: bool = False
    stop: list[str] | str | None = None
    seed: int | None = None
    use_kv_cache: bool = True
    include_token_details: bool = False


class TokenizeRequest(BaseModel):
    messages: list[ChatMessage] | None = None
    text: str | None = None


class KVBenchmarkRequest(BaseModel):
    prompt: str = "Explain how the KV cache works in LLM inference."
    num_tokens: int = Field(default=40, ge=8, le=128)


class BatchBenchmarkItem(BaseModel):
    prompt: str
    max_tokens: int = Field(default=32, ge=4, le=128)


class BatchBenchmarkRequest(BaseModel):
    items: list[BatchBenchmarkItem] | None = None
    concurrency: int = Field(default=6, ge=2, le=12)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[dict[str, Any]]
    usage: UsageInfo
    inference_metrics: dict[str, Any] | None = None
