# Gemma LLM Inference Server (Python · C++20 · Rust)

An educational, tri-language **LLM inference engine and OpenAI-compatible server** built to learn how modern LLM serving works end to end — implemented side by side in **Python (PyTorch + FastAPI)**, **C++20 (zero-dependency + OpenMP)**, and **Rust (Tokio + Axum)**.

All three servers load the **exact same `model.safetensors` Gemma checkpoint**, implement the **exact same transformer math, KV cache, sampling pipeline, continuous batching scheduler, and SSE streaming API**, produce **identical greedy token outputs**, and serve the same interactive **Gemma Inference Lab** web UI.

---

## Repository Structure

```text
gemma-inference-server/
├── python/          # PyTorch + FastAPI engine (pure-PyTorch Gemma + Hugging Face google/gemma-*)
├── cpp/             # Zero-dependency C++20 + OpenMP engine & POSIX HTTP/SSE server
├── rust/            # Pure-Rust Gemma engine + Tokio/Axum async HTTP/SSE server
├── web/             # Shared Gemma Inference Lab playground (served by all 3 servers)
├── scripts/         # Checkpoint trainer, SSE client walkthrough, tri-language benchmark
└── checkpoints/     # Auto-generated tiny-gemma safetensors checkpoint (gitignored)
```

---

## Concept-to-Code Map Across All Three Languages

| LLM Inference Concept | Python (`python/src/gemma_server/`) | C++20 (`cpp/src/`) | Rust (`rust/src/`) |
| --- | --- | --- | --- |
| **Gemma Transformer** (`RMSNorm (1+w)`, RoPE, GQA, GeGLU, `√d` embed scaling, tied LM head) | `model/gemma.py` | `gemma.hpp` | `gemma.rs` |
| **Safetensors Binary Loader** (`F32` / `BF16` / `F16`) | `model/loader.py` | `safetensors.hpp` | `safetensors.rs` |
| **Gemma Tokenizer & Turn Template** | `model/tokenizer.py` | `tokenizer.hpp` | `tokenizer.rs` |
| **Explicit Per-Sequence KV Cache** | `engine/kv_cache.py` | `kv_cache.hpp` | `kv_cache.rs` |
| **Sampling** (Greedy, Temperature, Top-K, Top-P, Repetition Penalty) | `engine/sampler.py` | `sampler.hpp` | `sampler.rs` |
| **Continuous (Iteration-Level) Batching Scheduler** | `engine/scheduler.py` | `scheduler.hpp` | `scheduler.rs` |
| **OpenAI-Compatible HTTP & SSE Streaming Server** | `api/server.py` | `server.hpp` | `server.rs` |

---

## Quick Start

### 1. Generate the Shared `tiny-gemma` Checkpoint (Once)

```bash
git clone https://github.com/jasn9/gemma-inference-server.git
cd gemma-inference-server

python3 -m venv .venv
source .venv/bin/activate
pip install -e "./python[dev]"

# Trains a tiny 4-layer pure-PyTorch Gemma checkpoint into checkpoints/tiny-gemma/ (~12s on CPU)
python scripts/train_tiny_gemma.py
```

---

### 2. Run the Python Server (Port `8000`)

```bash
# Zero-setup tiny-gemma mode
gemma-server --mode tiny-gemma --port 8000 --max-batch-size 4

# Run Python unit & integration tests
pytest python/tests -v
```

### 3. Build & Run the C++20 Server (Port `8001`)

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j

# Run C++ unit tests
./cpp/build/test_engine

# Start the C++20 HTTP/SSE server
./cpp/build/gemma-server-cpp \
  --checkpoint checkpoints/tiny-gemma \
  --web-dir web \
  --port 8001 \
  --max-batch-size 4
```

### 4. Build & Run the Rust Server (Port `8002`)

```bash
# Run Rust unit & integration tests
cargo test --manifest-path rust/Cargo.toml

# Build & start the Rust Axum HTTP/SSE server
cargo build --release --manifest-path rust/Cargo.toml
./rust/target/release/gemma-server-rs \
  --checkpoint checkpoints/tiny-gemma \
  --web-dir web \
  --port 8002 \
  --max-batch-size 4
```

### 5. Benchmark All Three Side by Side

With all three servers running on ports `8000`, `8001`, and `8002`:

```bash
python scripts/benchmark_all_three.py
```

This verifies identical greedy output across Python, C++20, and Rust and compares single-request TTFT/ITL, 6-request continuous batching throughput, and KV cache ON vs. OFF scaling.

Example observed results on 2 vCPUs (shared `tiny-gemma` `model.safetensors`, 828K params):

| Runtime | TTFT | Avg ITL | 1-Req Throughput | 6-Req Batch (4 slots) | KV ON / OFF (40 tok) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Python (PyTorch)** | 31.65 ms | 6.80 ms | 134.7 tok/s | 298.6 tok/s | 203.6 / 294.7 ms (1.45×) |
| **C++20 (Native + OpenMP)** | 13.33 ms | 1.07 ms | 750.2 tok/s | 700.7 tok/s | 51.1 / 850.5 ms (16.64×) |
| **Rust (Tokio + Axum)** | 19.20 ms | 1.18 ms | 642.7 tok/s | 591.6 tok/s | 61.5 / 1480.5 ms (24.07×) |

---

## API Endpoints (Identical Across Python, C++20, and Rust)

- `GET /` — Interactive **Gemma Inference Lab** web playground (streaming token probability inspector, continuous batching Gantt chart, KV cache latency chart)
- `GET /health` — Server status, model name, active batch size, queue depth
- `GET /v1/models` — OpenAI-compatible model metadata
- `POST /v1/chat/completions` — OpenAI-compatible chat completions (`stream: true` SSE or `stream: false`)
- `POST /v1/completions` — OpenAI-compatible raw completions
- `POST /v1/debug/tokenize` — Inspect Gemma `<start_of_turn>` chat template and prompt token IDs
- `GET /v1/engine/metrics` — Live scheduler slots, waiting queue, KV cache bytes, and recent step trace
- `POST /v1/benchmark/kv-cache` — Live KV Cache ON vs. OFF micro-benchmark
- `POST /v1/benchmark/batch` — Live concurrent continuous-batching burst simulator

---

## Using Official Hugging Face Gemma Weights (Python Backend)

To serve real pretrained Gemma weights (e.g., `google/gemma-3-270m-it` or `google/gemma-3-1b-it` on CPU, or `google/gemma-2-2b-it` on GPU/MPS):

1. Accept the Gemma license on Hugging Face (e.g. `https://huggingface.co/google/gemma-3-270m-it`).
2. Create a Read access token at `https://huggingface.co/settings/tokens` and export it:
   ```bash
   export HF_TOKEN="hf_your_token_here"
   ```
3. Start the Python server in `huggingface` mode:
   ```bash
   gemma-server \
     --mode huggingface \
     --model google/gemma-3-270m-it \
     --device cpu \
     --dtype float32 \
     --max-batch-size 4 \
     --port 8000
   ```
