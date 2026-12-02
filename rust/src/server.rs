//! OpenAI-compatible Axum HTTP + SSE server serving the shared `web/` playground.

use crate::sampler::SamplingParams;
use crate::scheduler::{ContinuousBatchingEngine, TokenEvent};
use crate::tokenizer::ChatMessage;

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::Stream;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_BATCH_PROMPTS: [(&str, usize); 8] = [
    ("What is prefill vs decode in LLM inference?", 48),
    ("How does the KV cache work?", 24),
    ("What is continuous batching?", 56),
    ("What is Grouped-Query Attention in Gemma?", 20),
    ("How do temperature, top-k, and top-p sampling work?", 44),
    ("What is TTFT and ITL?", 18),
    ("What makes the Gemma architecture distinctive?", 36),
    ("How does streaming SSE work in an LLM server?", 28),
];

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<ContinuousBatchingEngine>,
    pub web_dir: PathBuf,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::Single(s) if !s.is_empty() => vec![s],
            StopParam::Single(_) => Vec::new(),
            StopParam::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

fn default_max_tokens() -> usize {
    96
}
fn default_temperature() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.9
}
fn default_top_k() -> usize {
    40
}
fn default_rep_penalty() -> f32 {
    1.08
}
fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default = "default_rep_penalty")]
    repetition_penalty: f32,
    #[serde(default)]
    stream: bool,
    stop: Option<StopParam>,
    seed: Option<u64>,
    #[serde(default = "default_true")]
    use_kv_cache: bool,
    #[serde(default)]
    include_token_details: bool,
}

#[derive(Deserialize)]
struct CompletionRequest {
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default = "default_rep_penalty")]
    repetition_penalty: f32,
    #[serde(default)]
    stream: bool,
    stop: Option<StopParam>,
    seed: Option<u64>,
    #[serde(default = "default_true")]
    use_kv_cache: bool,
    #[serde(default)]
    include_token_details: bool,
}

#[derive(Deserialize)]
struct TokenizeRequest {
    messages: Option<Vec<ChatMessage>>,
    text: Option<String>,
}

#[derive(Deserialize)]
struct KVBenchmarkRequest {
    prompt: Option<String>,
    num_tokens: Option<usize>,
}

#[derive(Deserialize)]
struct BatchItem {
    prompt: String,
    max_tokens: Option<usize>,
}

#[derive(Deserialize)]
struct BatchBenchmarkRequest {
    items: Option<Vec<BatchItem>>,
    concurrency: Option<usize>,
    temperature: Option<f32>,
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn build_token_detail(engine: &ContinuousBatchingEngine, ev: &TokenEvent) -> Value {
    let cands: Vec<Value> = ev
        .top_candidates
        .iter()
        .map(|&(tid, prob)| {
            json!({
                "token_id": tid,
                "token": engine.tokenizer.token_label(tid),
                "prob": round3(prob as f64),
            })
        })
        .collect();
    json!({
        "token_id": ev.token_id,
        "text": ev.text_delta,
        "prob": round3(ev.prob as f64),
        "step_ms": ev.step_ms,
        "phase": if ev.is_prefill { "prefill" } else { "decode" },
        "top_candidates": cands,
    })
}

fn serve_file(path: PathBuf, content_type: &'static str) -> Response {
    match fs::read(&path) {
        Ok(bytes) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, content_type)],
            bytes,
        )
            .into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "Not Found").into_response(),
    }
}

async fn index_handler(State(state): State<AppState>) -> Response {
    serve_file(state.web_dir.join("index.html"), "text/html; charset=utf-8")
}

async fn styles_handler(State(state): State<AppState>) -> Response {
    serve_file(state.web_dir.join("styles.css"), "text/css; charset=utf-8")
}

async fn app_js_handler(State(state): State<AppState>) -> Response {
    serve_file(
        state.web_dir.join("app.js"),
        "text/javascript; charset=utf-8",
    )
}

async fn health_handler(State(state): State<AppState>) -> Json<Value> {
    let m = state.engine.get_metrics();
    Json(json!({
        "status": "ok",
        "model": state.engine.served_model_name(),
        "mode": "rust-native",
        "device": "cpu",
        "dtype": "float32",
        "max_batch_size": state.engine.max_batch_size,
        "active_batch_size": m["scheduler"]["active_batch_size"],
        "queue_depth": m["scheduler"]["queue_depth"],
    }))
}

async fn models_handler(State(state): State<AppState>) -> Json<Value> {
    let cfg = &state.engine.model.config;
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.engine.served_model_name(),
            "object": "model",
            "created": unix_ts(),
            "owned_by": "gemma-inference-server-rs",
            "metadata": {
                "mode": "rust-native",
                "parameter_count": state.engine.model.parameter_count(),
                "num_layers": cfg.num_hidden_layers,
                "hidden_size": cfg.hidden_size,
                "num_attention_heads": cfg.num_attention_heads,
                "num_kv_heads": cfg.num_key_value_heads,
                "max_seq_len": state.engine.max_seq_len,
            }
        }]
    }))
}

async fn metrics_handler(State(state): State<AppState>) -> Json<Value> {
    Json(state.engine.get_metrics())
}

async fn tokenize_handler(
    State(state): State<AppState>,
    Json(payload): Json<TokenizeRequest>,
) -> Response {
    let formatted = if let Some(msgs) = payload.messages {
        state.engine.tokenizer.apply_chat_template(&msgs)
    } else if let Some(text) = payload.text {
        text
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Provide either 'messages' or 'text'."})),
        )
            .into_response();
    };
    let ids = state.engine.tokenizer.encode(&formatted, true);
    let tokens: Vec<Value> = ids
        .iter()
        .enumerate()
        .map(|(i, &tid)| {
            json!({
                "index": i,
                "id": tid,
                "text": state.engine.tokenizer.token_label(tid),
            })
        })
        .collect();
    Json(json!({
        "formatted_prompt": formatted,
        "token_count": ids.len(),
        "tokens": tokens,
    }))
    .into_response()
}

fn make_sse_stream(
    engine: Arc<ContinuousBatchingEngine>,
    mut rx: tokio::sync::mpsc::UnboundedReceiver<TokenEvent>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    req_id: String,
    created_ts: u64,
    is_chat: bool,
    include_details: bool,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let model_name = engine.served_model_name().to_string();

    async_stream_from_rx(move |tx_out| async move {
        struct CancelGuard(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for CancelGuard {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let _guard = CancelGuard(cancelled);

        if is_chat {
            let first = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}],
            });
            if tx_out.send(Ok(Event::default().data(first.to_string()))).is_err() {
                return;
            }
        }

        while let Some(ev) = rx.recv().await {
            if ev.finished {
                let metrics = ev.metrics.unwrap_or_else(|| json!({}));
                let choice = if is_chat {
                    json!({"index": 0, "delta": {}, "finish_reason": ev.finish_reason.unwrap_or_else(|| "stop".into())})
                } else {
                    json!({"index": 0, "text": "", "finish_reason": ev.finish_reason.unwrap_or_else(|| "stop".into())})
                };
                let fin = json!({
                    "id": req_id,
                    "object": if is_chat { "chat.completion.chunk" } else { "text_completion" },
                    "created": created_ts,
                    "model": model_name,
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": metrics["prompt_tokens"],
                        "completion_tokens": metrics["completion_tokens"],
                        "total_tokens": metrics["total_tokens"],
                    },
                    "inference_metrics": metrics,
                });
                let _ = tx_out.send(Ok(Event::default().data(fin.to_string())));
                let _ = tx_out.send(Ok(Event::default().data("[DONE]")));
                return;
            }

            let choice = if is_chat {
                json!({"index": 0, "delta": {"content": ev.text_delta}, "finish_reason": null})
            } else {
                json!({"index": 0, "text": ev.text_delta, "finish_reason": null})
            };
            let mut chunk = json!({
                "id": req_id,
                "object": if is_chat { "chat.completion.chunk" } else { "text_completion" },
                "created": created_ts,
                "model": model_name,
                "choices": [choice],
            });
            if include_details {
                chunk["token_detail"] = build_token_detail(&engine, &ev);
            }
            if tx_out.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                return;
            }
        }
    })
}

fn async_stream_from_rx<F, Fut>(
    producer: F,
) -> impl Stream<Item = Result<Event, Infallible>>
where
    F: FnOnce(tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(producer(tx));
    tokio_stream::wrappers::UnboundedReceiverStream::new(rx)
}

async fn run_generation(
    state: AppState,
    prompt_text: String,
    params: SamplingParams,
    stream: bool,
    use_kv_cache: bool,
    include_details: bool,
    is_chat: bool,
) -> Response {
    let created_ts = unix_ts();
    let mut sub = state.engine.submit(&prompt_text, params, use_kv_cache, None);

    if stream {
        let sse_stream = make_sse_stream(
            Arc::clone(&state.engine),
            sub.rx,
            sub.cancelled,
            sub.request_id,
            created_ts,
            is_chat,
            include_details,
        );
        return Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let mut full_text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut metrics = json!({});
    let mut details = Vec::new();

    while let Some(ev) = sub.rx.recv().await {
        if ev.finished {
            finish_reason = ev.finish_reason.unwrap_or_else(|| "stop".into());
            metrics = ev.metrics.unwrap_or_else(|| json!({}));
            break;
        }
        full_text.push_str(&ev.text_delta);
        if include_details {
            details.push(build_token_detail(&state.engine, &ev));
        }
    }

    let choice = if is_chat {
        json!({
            "index": 0,
            "message": {"role": "assistant", "content": full_text},
            "finish_reason": finish_reason,
        })
    } else {
        json!({
            "index": 0,
            "text": full_text,
            "finish_reason": finish_reason,
        })
    };

    let mut resp = json!({
        "id": sub.request_id,
        "object": if is_chat { "chat.completion" } else { "text_completion" },
        "created": created_ts,
        "model": state.engine.served_model_name(),
        "choices": [choice],
        "usage": {
            "prompt_tokens": metrics["prompt_tokens"],
            "completion_tokens": metrics["completion_tokens"],
            "total_tokens": metrics["total_tokens"],
        },
        "inference_metrics": metrics,
    });
    if include_details {
        resp["token_details"] = Value::Array(details);
    }
    Json(resp).into_response()
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    Json(body): Json<ChatCompletionRequest>,
) -> Response {
    if body.messages.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "messages must be a non-empty list"})),
        )
            .into_response();
    }
    let prompt_text = state.engine.tokenizer.apply_chat_template(&body.messages);
    let params = SamplingParams {
        max_tokens: body.max_tokens.clamp(1, 2048),
        temperature: body.temperature.clamp(0.0, 2.0),
        top_p: body.top_p.clamp(0.01, 1.0),
        top_k: body.top_k,
        repetition_penalty: body.repetition_penalty.clamp(0.5, 2.0),
        stop: body.stop.map(|s| s.into_vec()).unwrap_or_default(),
        seed: body.seed,
    };
    run_generation(
        state,
        prompt_text,
        params,
        body.stream,
        body.use_kv_cache,
        body.include_token_details,
        true,
    )
    .await
}

async fn completions_handler(
    State(state): State<AppState>,
    Json(body): Json<CompletionRequest>,
) -> Response {
    let params = SamplingParams {
        max_tokens: body.max_tokens.clamp(1, 2048),
        temperature: body.temperature.clamp(0.0, 2.0),
        top_p: body.top_p.clamp(0.01, 1.0),
        top_k: body.top_k,
        repetition_penalty: body.repetition_penalty.clamp(0.5, 2.0),
        stop: body.stop.map(|s| s.into_vec()).unwrap_or_default(),
        seed: body.seed,
    };
    run_generation(
        state,
        body.prompt,
        params,
        body.stream,
        body.use_kv_cache,
        body.include_token_details,
        false,
    )
    .await
}

async fn kv_benchmark_handler(
    State(state): State<AppState>,
    Json(body): Json<KVBenchmarkRequest>,
) -> Json<Value> {
    let prompt = body
        .prompt
        .unwrap_or_else(|| "Explain how the KV cache works in LLM inference.".to_string());
    let num_tokens = body.num_tokens.unwrap_or(40).clamp(8, 128);
    let formatted = state.engine.tokenizer.apply_chat_template(&[ChatMessage {
        role: "user".to_string(),
        content: prompt,
    }]);
    let engine = Arc::clone(&state.engine);
    let res = tokio::task::spawn_blocking(move || engine.benchmark_kv_cache(&formatted, num_tokens))
        .await
        .expect("kv benchmark task failed");
    Json(res)
}

async fn batch_benchmark_handler(
    State(state): State<AppState>,
    Json(body): Json<BatchBenchmarkRequest>,
) -> Json<Value> {
    let concurrency = body.concurrency.unwrap_or(6).clamp(2, 12);
    let temp = body.temperature.unwrap_or(0.2);

    let workload: Vec<(String, usize)> = if let Some(items) = body.items {
        if !items.is_empty() {
            items
                .into_iter()
                .map(|i| (i.prompt, i.max_tokens.unwrap_or(32).clamp(4, 128)))
                .collect()
        } else {
            (0..concurrency)
                .map(|i| {
                    let (p, m) = DEFAULT_BATCH_PROMPTS[i % DEFAULT_BATCH_PROMPTS.len()];
                    (p.to_string(), m)
                })
                .collect()
        }
    } else {
        (0..concurrency)
            .map(|i| {
                let (p, m) = DEFAULT_BATCH_PROMPTS[i % DEFAULT_BATCH_PROMPTS.len()];
                (p.to_string(), m)
            })
            .collect()
    };

    let batch_t0 = Instant::now();
    let step_before = state.engine.current_step_id();
    let mut handles = Vec::with_capacity(workload.len());

    for (idx, (prompt, max_tok)) in workload.iter().enumerate() {
        let formatted = state.engine.tokenizer.apply_chat_template(&[ChatMessage {
            role: "user".to_string(),
            content: prompt.clone(),
        }]);
        let params = SamplingParams {
            max_tokens: *max_tok,
            temperature: temp,
            top_p: 0.9,
            top_k: 40,
            ..Default::default()
        };
        let mut sub = state
            .engine
            .submit(&formatted, params, true, Some(format!("batch-{:02}", idx + 1)));
        let prompt_clone = prompt.clone();
        let target_max = *max_tok;

        handles.push(tokio::spawn(async move {
            let mut text = String::new();
            let mut finish_reason = "stop".to_string();
            let mut metrics = json!({});
            while let Some(ev) = sub.rx.recv().await {
                if ev.finished {
                    finish_reason = ev.finish_reason.unwrap_or_else(|| "stop".into());
                    metrics = ev.metrics.unwrap_or_else(|| json!({}));
                    break;
                }
                text.push_str(&ev.text_delta);
            }
            let admitted_ms = sub
                .timing
                .admitted_at
                .lock()
                .unwrap()
                .map(|t| t.duration_since(batch_t0).as_secs_f64() * 1000.0)
                .unwrap_or(0.0);
            let first_ms = sub
                .timing
                .first_token_at
                .lock()
                .unwrap()
                .map(|t| t.duration_since(batch_t0).as_secs_f64() * 1000.0)
                .unwrap_or(0.0);
            let finished_ms = sub
                .timing
                .finished_at
                .lock()
                .unwrap()
                .map(|t| t.duration_since(batch_t0).as_secs_f64() * 1000.0)
                .unwrap_or_else(|| batch_t0.elapsed().as_secs_f64() * 1000.0);

            let preview: String = text.chars().take(160).collect();
            json!({
                "request_id": sub.request_id,
                "prompt": prompt_clone,
                "target_max_tokens": target_max,
                "output_preview": preview,
                "finish_reason": finish_reason,
                "admitted_offset_ms": round2(admitted_ms),
                "first_token_offset_ms": round2(first_ms),
                "finished_offset_ms": round2(finished_ms),
                "metrics": metrics,
            })
        }));
    }

    let mut results = Vec::with_capacity(handles.len());
    let mut total_completion_tokens = 0u64;
    for h in handles {
        let r = h.await.expect("batch worker failed");
        total_completion_tokens += r["metrics"]["completion_tokens"].as_u64().unwrap_or(0);
        results.push(r);
    }

    let wall_ms = batch_t0.elapsed().as_secs_f64() * 1000.0;
    let agg_tps = (total_completion_tokens as f64) / (wall_ms / 1000.0).max(1e-6);

    Json(json!({
        "concurrency": workload.len(),
        "max_batch_size": state.engine.max_batch_size,
        "wall_time_ms": round2(wall_ms),
        "total_completion_tokens": total_completion_tokens,
        "aggregate_tokens_per_sec": round2(agg_tps),
        "requests": results,
        "scheduler_trace": state.engine.get_steps_after(step_before),
    }))
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/static/styles.css", get(styles_handler))
        .route("/static/app.js", get(app_js_handler))
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/debug/tokenize", post(tokenize_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/engine/metrics", get(metrics_handler))
        .route("/v1/benchmark/kv-cache", post(kv_benchmark_handler))
        .route("/v1/benchmark/batch", post(batch_benchmark_handler))
        .with_state(state)
}
