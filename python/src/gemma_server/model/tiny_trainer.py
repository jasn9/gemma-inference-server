"""Micro-trainer for the zero-setup `tiny-gemma` educational checkpoint.

Trains our pure-PyTorch `GemmaForCausalLM` (4 layers, 128 hidden dim, GQA 4Q/2KV)
on a compact curated Q&A corpus about LLM inference concepts. Training takes ~3
seconds on CPU and saves standard `model.safetensors` + `config.json` +
`tokenizer.json` files so every inference request in `tiny-gemma` mode executes
real Gemma transformer math while generating readable, domain-relevant text.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from gemma_server.config import GemmaArchConfig
from gemma_server.model.gemma import GemmaForCausalLM
from gemma_server.model.tokenizer import TinyGemmaTokenizer

# Curated educational Q&A dialogues formatted in Gemma's turn template.
EDUCATIONAL_DIALOGUES: list[tuple[str, str]] = [
    (
        "What is prefill vs decode in LLM inference?",
        "LLM inference splits into two phases. Prefill processes all prompt tokens in parallel, making it compute-bound and determining time to first token (TTFT). Decode generates one token at a time using the KV cache, making it memory-bandwidth-bound and determining inter-token latency (ITL).",
    ),
    (
        "Explain prefill and decode.",
        "Prefill computes attention across the entire prompt in one parallel pass and fills the KV cache. Decode then runs one new token per step, reusing cached keys and values to predict the next token quickly.",
    ),
    (
        "How does the KV cache work?",
        "The KV cache stores the Key and Value tensors computed for every past token in each transformer layer. During decode, the model only projects the newest token and appends its K and V vectors to the cache, avoiding redundant O(N^2) recomputation.",
    ),
    (
        "Why is KV cache important for serving?",
        "Without a KV cache, generating each token requires reprocessing the entire prompt and prior output. Caching keys and values cuts per-step linear work to O(1), drastically lowering inter-token latency at the cost of extra memory proportional to layers, KV heads, and sequence length.",
    ),
    (
        "What is continuous batching?",
        "Continuous batching, also called iteration-level batching, schedules requests at every single decode step instead of waiting for the longest sequence in a static batch to finish. As soon as one request emits EOS, its slot is freed and a waiting prompt joins immediately.",
    ),
    (
        "How does continuous batching improve throughput?",
        "Static batching wastes compute padding finished sequences until the slowest request ends. Continuous batching evicts finished sequences immediately and admits queued requests on the next iteration, maximizing batch utilization and tokens per second.",
    ),
    (
        "What is Grouped-Query Attention in Gemma?",
        "Grouped-Query Attention (GQA) shares fewer Key and Value heads across multiple Query heads. Gemma uses GQA to shrink the KV cache memory footprint and reduce memory bandwidth bottlenecks during autoregressive decoding.",
    ),
    (
        "How do temperature, top-k, and top-p sampling work?",
        "Temperature scales logits before softmax: zero is greedy argmax, lower values sharpen choices, and higher values add diversity. Top-k keeps only the k highest-scoring tokens, while top-p nucleus sampling keeps the smallest token set whose cumulative probability reaches p.",
    ),
    (
        "What is TTFT and ITL?",
        "TTFT stands for Time to First Token, measuring how long a user waits for the initial streamed token after prefill finishes. ITL stands for Inter-Token Latency, measuring the time between consecutive decode tokens.",
    ),
    (
        "What makes the Gemma architecture distinctive?",
        "Gemma is a decoder-only transformer featuring RMSNorm with (1 + weight) scaling, Rotary Positional Embeddings (RoPE), Grouped-Query Attention, GeGLU feed-forward layers, and token embeddings scaled by sqrt(hidden_size) with a tied output head.",
    ),
    (
        "How does streaming SSE work in an LLM server?",
        "With Server-Sent Events (SSE), the inference server keeps an HTTP response open and pushes each newly decoded token as a JSON data chunk the moment the sampler produces it, ending with a [DONE] sentinel.",
    ),
    (
        "Hello! Who are you?",
        "Hello! I am Tiny Gemma, a compact pure-PyTorch Gemma transformer running inside this educational LLM inference server. Ask me about prefill, decode, KV cache, continuous batching, sampling, or Gemma architecture.",
    ),
]


def _format_training_examples(tokenizer: TinyGemmaTokenizer) -> list[list[int]]:
    examples: list[list[int]] = []
    for user_msg, assistant_msg in EDUCATIONAL_DIALOGUES:
        text = (
            f"<start_of_turn>user\n{user_msg}<end_of_turn>\n"
            f"<start_of_turn>model\n{assistant_msg}<end_of_turn>\n"
        )
        ids = tokenizer.encode(text, add_bos=True) + [tokenizer.eos_token_id]
        examples.append(ids)
    return examples


def train_and_save_tiny_gemma(
    output_dir: Path,
    steps: int = 100,
    lr: float = 4e-3,
    seed: int = 42,
    verbose: bool = False,
) -> tuple[GemmaArchConfig, TinyGemmaTokenizer, float]:
    """Train a tiny Gemma checkpoint on the inference corpus and save to `output_dir`."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)

    raw_texts = [
        f"<start_of_turn>user\n{u}<end_of_turn>\n<start_of_turn>model\n{a}<end_of_turn>\n"
        for u, a in EDUCATIONAL_DIALOGUES
    ]
    tokenizer = TinyGemmaTokenizer.build_from_corpus(raw_texts, max_vocab_size=512)

    config = GemmaArchConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    model = GemmaForCausalLM(config)
    model.train()

    examples = _format_training_examples(tokenizer)
    max_len = max(len(seq) for seq in examples)

    # Pad into a single compact training batch [N, max_len]
    padded = torch.full((len(examples), max_len), tokenizer.pad_token_id, dtype=torch.long)
    for i, seq in enumerate(examples):
        padded[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

    inputs = padded[:, :-1]
    targets = padded[:, 1:]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

    final_loss = 0.0
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, config.vocab_size),
            targets.reshape(-1),
            ignore_index=tokenizer.pad_token_id,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        final_loss = float(loss.item())
        if verbose and (step == 1 or step % 60 == 0 or step == steps):
            print(f"[tiny-gemma] step {step:3d}/{steps} | loss={final_loss:.4f}")

    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(output_dir / "model.safetensors"))
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    tokenizer.save(output_dir / "tokenizer.json")

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"[tiny-gemma] saved checkpoint to {output_dir} "
            f"({model.parameter_count():,} params, vocab={config.vocab_size}, {elapsed:.2f}s)"
        )
    return config, tokenizer, final_loss
