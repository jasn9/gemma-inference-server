"""Token sampling and decoding pipeline for autoregressive generation.

Once the transformer produces raw unnormalized scores (`logits`) over the entire
vocabulary for the next token position, the sampler converts those logits into
the next token ID using configurable decoding strategies:

1. Repetition penalty: gently dampens logits of previously generated tokens.
2. Greedy decoding (`temperature == 0`): deterministically picks `argmax(logits)`.
3. Temperature scaling: divides logits by `T`. Lower `T` sharpens the distribution
   (more deterministic); higher `T` flattens it (more creative/diverse).
4. Top-K filtering: keeps only the `k` highest-scoring vocabulary tokens.
5. Top-P (nucleus) filtering: keeps the smallest set of top tokens whose
   cumulative probability mass reaches `p`.
6. Multinomial draw: samples one token according to the resulting probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class SamplingParams:
    """Per-request decoding configuration."""

    max_tokens: int = 96
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.08
    stop: tuple[str, ...] = ()
    seed: int | None = None


@dataclass
class SampledToken:
    """Output of a single sampling step, including top candidate probabilities."""

    token_id: int
    prob: float
    top_candidates: list[tuple[int, float]]  # [(token_id, probability), ...]


def apply_repetition_penalty(
    logits: torch.Tensor,
    generated_ids: list[int],
    penalty: float,
) -> torch.Tensor:
    """Apply Keskar et al. (CTRL) repetition penalty to 1D logits."""
    if penalty == 1.0 or not generated_ids:
        return logits
    logits = logits.clone()
    unique_ids = set(generated_ids)
    for token_id in unique_ids:
        if 0 <= token_id < logits.shape[-1]:
            score = logits[token_id]
            logits[token_id] = score * penalty if score < 0 else score / penalty
    return logits


def top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Mask out all tokens outside the top-k highest logits."""
    if top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    top_values, _ = torch.topk(logits, top_k)
    cutoff = top_values[..., -1, None]
    return torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus sampling: keep only the smallest prefix of sorted tokens with cumsum >= top_p."""
    if top_p >= 1.0 or top_p <= 0.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Shift right so the token that pushes cumulative prob over top_p is kept.
    remove_mask = cumulative_probs > top_p
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False

    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
    # Scatter filtered logits back to original vocabulary indices.
    filtered = torch.full_like(logits, float("-inf"))
    filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    return filtered


def sample_next_token(
    logits: torch.Tensor,
    params: SamplingParams,
    generated_ids: list[int] | None = None,
    generator: torch.Generator | None = None,
    top_n_inspect: int = 5,
) -> SampledToken:
    """Sample a single next token from a 1D `[vocab_size]` logit vector."""
    work = logits.detach().float()
    if generated_ids:
        work = apply_repetition_penalty(work, generated_ids, params.repetition_penalty)

    # Greedy path
    if params.temperature <= 0.0:
        probs = F.softmax(work, dim=-1)
        token_id = int(torch.argmax(probs).item())
        top_vals, top_idx = torch.topk(probs, k=min(top_n_inspect, probs.shape[-1]))
        return SampledToken(
            token_id=token_id,
            prob=float(probs[token_id].item()),
            top_candidates=[
                (int(i.item()), float(v.item())) for i, v in zip(top_idx, top_vals)
            ],
        )

    # Temperature scaling -> Top-K -> Top-P
    work = work / params.temperature
    work = top_k_filter(work, params.top_k)
    work = top_p_filter(work, params.top_p)

    probs = F.softmax(work, dim=-1)
    # Guard against numerical edge cases (all -inf)
    if torch.isnan(probs).any() or probs.sum() <= 0:
        probs = F.softmax(logits.detach().float(), dim=-1)

    sampled = torch.multinomial(probs, num_samples=1, generator=generator)
    token_id = int(sampled.item())
    top_vals, top_idx = torch.topk(probs, k=min(top_n_inspect, probs.shape[-1]))

    return SampledToken(
        token_id=token_id,
        prob=float(probs[token_id].item()),
        top_candidates=[
            (int(i.item()), float(v.item())) for i, v in zip(top_idx, top_vals)
        ],
    )
