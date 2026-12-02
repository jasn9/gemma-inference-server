# Gemma LLM Inference Server

An educational, readable **PyTorch LLM inference engine and OpenAI-compatible FastAPI server** built to learn how modern LLM serving works end to end — from raw Gemma transformer math and KV caching up to continuous batching, SSE streaming, and real `google/gemma-*` model weights.

## What You Can Learn From This Codebase

| LLM Inference Concept | Where It Lives | What to Look For |
| --- | --- | --- |
| **Gemma Transformer Architecture** | `src/gemma_server/model/gemma.py` | `GemmaRMSNorm` `(1 + weight)`, RoPE, Grouped-Query Attention (GQA), GeGLU MLP, `sqrt(hidden_size)` embedding scaling, tied LM head |
| **Prefill vs. Decode & KV Cache** | `src/gemma_server/engine/kv_cache.py` & `gemma.py` | Pre-allocated per-sequence K/V tensors, memory formula `2 × L × H_kv × D × seq_len × bytes`, ragged variable-length batched attention |
| **Sampling & Decoding** | `src/gemma_server/engine/sampler.py` | Greedy (`T=0`), temperature scaling, Top-K, Top-P (nucleus), repetition penalty, top-5 candidate probability inspection |
| **Continuous (Iteration-Level) Batching** | `src/gemma_server/engine/scheduler.py` | Waiting queue → slot admission → prefill → batched decode step → immediate eviction on `<eos>` or `max_tokens` |
| **OpenAI-Compatible SSE Streaming** | `src/gemma_server/api/server.py` | `/v1/chat/completions`, `/v1/completions`, `text/event-stream` token chunks, TTFT & ITL telemetry |
| **Interactive Inference Lab UI** | `src/gemma_server/web/` | Playground with token probability inspector, Gemma chat template viewer, continuous batching Gantt timeline, and KV Cache ON/OFF latency chart |

---

## Quick Start (Zero-Setup `tiny-gemma` Mode)

```bash
git clone https://github.com/jasn9/gemma-inference-server.git
cd gemma-inference-server

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Start the server (auto-trains a tiny pure-PyTorch Gemma checkpoint on first boot)
gemma-server --mode tiny-gemma --port 8000
```

Open the interactive **Gemma Inference Lab** in your browser at `/` (or call the API directly):

```bash
# Non-streaming chat completion
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tiny-gemma-from-scratch",
    "messages": [{"role": "user", "content": "What is prefill vs decode in LLM inference?"}],
    "temperature": 0.2,
    "max_tokens": 72
  }' | jq .

# Streaming SSE chat completion
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tiny-gemma-from-scratch",
    "messages": [{"role": "user", "content": "How does the KV cache work?"}],
    "stream": true
  }'
```

Or run the included client walkthrough script:

```bash
python scripts/client_example.py http://127.0.0.1:8000
```

---

## Switching to Real Pretrained Gemma Weights (Hugging Face)

When you are ready to serve an official open-weights Gemma checkpoint (such as **`google/gemma-3-270m-it`** or **`google/gemma-3-1b-it`** for CPU, or **`google/gemma-2-2b-it`** on GPU):

1. Accept the Gemma license on Hugging Face (e.g. `https://huggingface.co/google/gemma-3-270m-it`).
2. Export your Hugging Face access token:
   ```bash
   export HF_TOKEN="hf_..."
   ```
3. Start the server in `huggingface` mode:
   ```bash
   gemma-server \
     --mode huggingface \
     --model google/gemma-3-270m-it \
     --device cpu \
     --dtype float32 \
     --max-batch-size 4 \
     --port 8000
   ```

The exact same scheduler, sampler, KV-cache benchmark, SSE streaming API, and web playground work seamlessly with real Gemma checkpoints.

You can also point the official `openai` Python SDK straight at this server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
stream = client.chat.completions.create(
    model="google/gemma-3-270m-it",
    messages=[{"role": "user", "content": "Explain KV caching in 2 sentences."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## Running Tests

```bash
source .venv/bin/activate
pytest -v
```
