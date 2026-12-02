//! Continuous (Iteration-Level) Batching Engine in pure Rust.
//!
//! Runs a dedicated background scheduler thread driving `GemmaModel` while
//! pushing `TokenEvent`s over lock-free `tokio::sync::mpsc::UnboundedSender`
//! channels for zero-delay async SSE streaming via Axum.

use crate::gemma::GemmaModel;
use crate::kv_cache::SequenceKVCache;
use crate::sampler::{sample_next_token, Rng64, SampledToken, SamplingParams};
use crate::tokenizer::TinyGemmaTokenizer;

use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[derive(Debug, Clone)]
pub struct TokenEvent {
    pub token_id: Option<usize>,
    pub text_delta: String,
    pub prob: f32,
    pub top_candidates: Vec<(usize, f32)>,
    pub step_ms: f64,
    pub is_prefill: bool,
    pub finished: bool,
    pub finish_reason: Option<String>,
    pub metrics: Option<Value>,
}

#[derive(Clone)]
pub struct StepTrace {
    pub step_id: usize,
    pub phase: String,
    pub batch_size: usize,
    pub request_ids: Vec<String>,
    pub duration_ms: f64,
    pub tokens_generated: usize,
    pub kv_cache_used_bytes: usize,
    pub queue_depth: usize,
}

#[derive(Clone)]
pub struct RequestSummary {
    pub request_id: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub use_kv_cache: bool,
    pub ttft_ms: f64,
    pub avg_itl_ms: f64,
    pub total_ms: f64,
    pub tokens_per_sec: f64,
    pub finish_reason: String,
}

pub struct RequestTiming {
    pub admitted_at: Mutex<Option<Instant>>,
    pub first_token_at: Mutex<Option<Instant>>,
    pub finished_at: Mutex<Option<Instant>>,
}

struct ActiveRequest {
    request_id: String,
    prompt_ids: Vec<usize>,
    sampling_params: SamplingParams,
    use_kv_cache: bool,
    tx: mpsc::UnboundedSender<TokenEvent>,
    cancelled: Arc<AtomicBool>,
    timing: Arc<RequestTiming>,

    state: &'static str,
    kv_cache: Option<SequenceKVCache>,
    generated_ids: Vec<usize>,
    generated_text: String,
    finish_reason: Option<String>,

    created_at: Instant,
    prefill_ms: f64,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    finished_at: Option<Instant>,
    itl_ms: Vec<f64>,
    rng: Rng64,
}

impl ActiveRequest {
    fn build_metrics(&self) -> Value {
        let end_t = self.finished_at.unwrap_or_else(Instant::now);
        let total_ms = end_t.duration_since(self.created_at).as_secs_f64() * 1000.0;
        let ttft_ms = self
            .first_token_at
            .map(|t| t.duration_since(self.created_at).as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let avg_itl = if self.itl_ms.is_empty() {
            0.0
        } else {
            self.itl_ms.iter().sum::<f64>() / (self.itl_ms.len() as f64)
        };
        let tps = if !self.generated_ids.is_empty() {
            (self.generated_ids.len() as f64) / (total_ms / 1000.0).max(1e-6)
        } else {
            0.0
        };
        let decode_sec = end_t
            .duration_since(self.first_token_at.unwrap_or(self.created_at))
            .as_secs_f64()
            .max(1e-6);
        let decode_tps = if self.generated_ids.len() > 1 {
            ((self.generated_ids.len() - 1) as f64) / decode_sec
        } else {
            tps
        };

        json!({
            "request_id": self.request_id,
            "prompt_tokens": self.prompt_ids.len(),
            "completion_tokens": self.generated_ids.len(),
            "total_tokens": self.prompt_ids.len() + self.generated_ids.len(),
            "use_kv_cache": self.use_kv_cache,
            "prefill_ms": round2(self.prefill_ms),
            "ttft_ms": round2(ttft_ms),
            "avg_itl_ms": round2(avg_itl),
            "total_ms": round2(total_ms),
            "tokens_per_sec": round2(tps),
            "decode_tokens_per_sec": round2(decode_tps),
            "finish_reason": self.finish_reason,
        })
    }
}

pub struct SubmittedRequest {
    pub request_id: String,
    pub rx: mpsc::UnboundedReceiver<TokenEvent>,
    pub cancelled: Arc<AtomicBool>,
    pub timing: Arc<RequestTiming>,
}

struct EngineState {
    waiting_queue: VecDeque<ActiveRequest>,
    running_batch: Vec<ActiveRequest>,
    step_counter: usize,
    total_requests_served: usize,
    total_prompt_tokens: usize,
    total_generated_tokens: usize,
    recent_steps: VecDeque<StepTrace>,
    completed_requests: VecDeque<RequestSummary>,
    throughput_window: VecDeque<(Instant, usize)>,
}

impl EngineState {
    fn current_kv_bytes(&self) -> usize {
        self.running_batch
            .iter()
            .filter_map(|r| r.kv_cache.as_ref().map(|c| c.used_bytes()))
            .sum()
    }
}

pub struct ContinuousBatchingEngine {
    pub model: Arc<GemmaModel>,
    pub tokenizer: Arc<TinyGemmaTokenizer>,
    pub max_batch_size: usize,
    pub max_seq_len: usize,
    started_at: Instant,
    state: Arc<(Mutex<EngineState>, Condvar)>,
    compute_lock: Arc<Mutex<()>>,
    stop_flag: Arc<AtomicBool>,
    req_seq: AtomicU64,
    worker: Mutex<Option<thread::JoinHandle<()>>>,
}

impl ContinuousBatchingEngine {
    pub fn new(
        model: GemmaModel,
        tokenizer: TinyGemmaTokenizer,
        max_batch_size: usize,
        max_seq_len: usize,
    ) -> Arc<Self> {
        let clamped_seq = max_seq_len.min(model.config.max_position_embeddings);
        let engine = Arc::new(Self {
            model: Arc::new(model),
            tokenizer: Arc::new(tokenizer),
            max_batch_size: max_batch_size.max(1),
            max_seq_len: clamped_seq,
            started_at: Instant::now(),
            state: Arc::new((
                Mutex::new(EngineState {
                    waiting_queue: VecDeque::new(),
                    running_batch: Vec::new(),
                    step_counter: 0,
                    total_requests_served: 0,
                    total_prompt_tokens: 0,
                    total_generated_tokens: 0,
                    recent_steps: VecDeque::with_capacity(80),
                    completed_requests: VecDeque::with_capacity(40),
                    throughput_window: VecDeque::with_capacity(200),
                }),
                Condvar::new(),
            )),
            compute_lock: Arc::new(Mutex::new(())),
            stop_flag: Arc::new(AtomicBool::new(false)),
            req_seq: AtomicU64::new(1),
            worker: Mutex::new(None),
        });

        let eng_clone = Arc::clone(&engine);
        let handle = thread::Builder::new()
            .name("gemma-rs-scheduler".to_string())
            .spawn(move || eng_clone.worker_loop())
            .expect("failed to spawn scheduler thread");
        *engine.worker.lock().unwrap() = Some(handle);
        engine
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        self.state.1.notify_all();
        if let Some(handle) = self.worker.lock().unwrap().take() {
            let _ = handle.join();
        }
    }

    pub fn served_model_name(&self) -> &'static str {
        "tiny-gemma-rust"
    }

    pub fn submit(
        &self,
        prompt_text: &str,
        params: SamplingParams,
        use_kv_cache: bool,
        custom_id: Option<String>,
    ) -> SubmittedRequest {
        let request_id = custom_id.unwrap_or_else(|| {
            format!("req-rs-{}", self.req_seq.fetch_add(1, Ordering::Relaxed))
        });
        let mut prompt_ids = self.tokenizer.encode(prompt_text, true);
        if prompt_ids.len() >= self.max_seq_len {
            prompt_ids.truncate(self.max_seq_len - 1);
        }
        if prompt_ids.is_empty() {
            prompt_ids.push(self.tokenizer.bos_token_id);
        }

        let seed = params.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42)
        });

        let (tx, rx) = mpsc::unbounded_channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let timing = Arc::new(RequestTiming {
            admitted_at: Mutex::new(None),
            first_token_at: Mutex::new(None),
            finished_at: Mutex::new(None),
        });

        let active = ActiveRequest {
            request_id: request_id.clone(),
            prompt_ids,
            sampling_params: params,
            use_kv_cache,
            tx,
            cancelled: Arc::clone(&cancelled),
            timing: Arc::clone(&timing),
            state: "waiting",
            kv_cache: None,
            generated_ids: Vec::new(),
            generated_text: String::new(),
            finish_reason: None,
            created_at: Instant::now(),
            prefill_ms: 0.0,
            first_token_at: None,
            last_token_at: None,
            finished_at: None,
            itl_ms: Vec::new(),
            rng: Rng64::new(seed),
        };

        {
            let mut guard = self.state.0.lock().unwrap();
            guard.waiting_queue.push_back(active);
        }
        self.state.1.notify_one();

        SubmittedRequest {
            request_id,
            rx,
            cancelled,
            timing,
        }
    }

    fn apply_sampled_token(
        &self,
        req: &mut ActiveRequest,
        sampled: SampledToken,
        step_ms: f64,
        is_prefill: bool,
        st: &mut EngineState,
    ) -> bool {
        let now = Instant::now();
        if is_prefill {
            req.first_token_at = Some(now);
            *req.timing.first_token_at.lock().unwrap() = Some(now);
            req.prefill_ms = step_ms;
        } else if let Some(prev) = req.last_token_at {
            req.itl_ms.push(now.duration_since(prev).as_secs_f64() * 1000.0);
        }
        req.last_token_at = Some(now);

        let is_eos = self.tokenizer.is_stop_token(sampled.token_id);
        let delta = if is_eos {
            String::new()
        } else {
            self.tokenizer.decode_token(sampled.token_id)
        };
        if !is_eos {
            req.generated_ids.push(sampled.token_id);
            req.generated_text.push_str(&delta);
            st.total_generated_tokens += 1;
        }

        let finish_reason = if is_eos {
            Some("stop".to_string())
        } else if req
            .sampling_params
            .stop
            .iter()
            .any(|s| !s.is_empty() && req.generated_text.contains(s))
        {
            Some("stop".to_string())
        } else if req.generated_ids.len() >= req.sampling_params.max_tokens {
            Some("length".to_string())
        } else if req.prompt_ids.len() + req.generated_ids.len() >= self.max_seq_len - 1 {
            Some("length".to_string())
        } else {
            None
        };

        if let Some(reason) = finish_reason {
            req.finish_reason = Some(reason.clone());
            req.finished_at = Some(now);
            *req.timing.finished_at.lock().unwrap() = Some(now);
            req.state = "finished";
            let metrics = req.build_metrics();

            if !delta.is_empty() {
                let _ = req.tx.send(TokenEvent {
                    token_id: Some(sampled.token_id),
                    text_delta: delta,
                    prob: sampled.prob,
                    top_candidates: sampled.top_candidates,
                    step_ms: round2(step_ms),
                    is_prefill,
                    finished: false,
                    finish_reason: None,
                    metrics: None,
                });
            }
            let _ = req.tx.send(TokenEvent {
                token_id: None,
                text_delta: String::new(),
                prob: 0.0,
                top_candidates: Vec::new(),
                step_ms: 0.0,
                is_prefill: false,
                finished: true,
                finish_reason: Some(reason.clone()),
                metrics: Some(metrics.clone()),
            });

            st.total_requests_served += 1;
            st.completed_requests.push_back(RequestSummary {
                request_id: req.request_id.clone(),
                prompt_tokens: req.prompt_ids.len(),
                completion_tokens: req.generated_ids.len(),
                use_kv_cache: req.use_kv_cache,
                ttft_ms: metrics["ttft_ms"].as_f64().unwrap_or(0.0),
                avg_itl_ms: metrics["avg_itl_ms"].as_f64().unwrap_or(0.0),
                total_ms: metrics["total_ms"].as_f64().unwrap_or(0.0),
                tokens_per_sec: metrics["tokens_per_sec"].as_f64().unwrap_or(0.0),
                finish_reason: reason,
            });
            if st.completed_requests.len() > 40 {
                st.completed_requests.pop_front();
            }
            return true;
        }

        let _ = req.tx.send(TokenEvent {
            token_id: Some(sampled.token_id),
            text_delta: delta,
            prob: sampled.prob,
            top_candidates: sampled.top_candidates,
            step_ms: round2(step_ms),
            is_prefill,
            finished: false,
            finish_reason: None,
            metrics: None,
        });
        req.state = "decoding";
        false
    }

    fn worker_loop(&self) {
        let (lock, cvar) = &*self.state;
        while !self.stop_flag.load(Ordering::SeqCst) {
            {
                let mut st = lock.lock().unwrap();
                if st.waiting_queue.is_empty() && st.running_batch.is_empty() {
                    let (guard, _) = cvar
                        .wait_timeout(st, Duration::from_millis(50))
                        .unwrap();
                    st = guard;
                    if st.waiting_queue.is_empty() && st.running_batch.is_empty() {
                        continue;
                    }
                }
            }
            if self.stop_flag.load(Ordering::SeqCst) {
                break;
            }

            let _comp = self.compute_lock.lock().unwrap();
            let mut st = lock.lock().unwrap();

            // Evict cancelled
            st.waiting_queue
                .retain(|r| !r.cancelled.load(Ordering::Relaxed) && !r.tx.is_closed());
            st.running_batch
                .retain(|r| !r.cancelled.load(Ordering::Relaxed) && !r.tx.is_closed());

            // Admit waiting requests into free slots
            let mut newly_admitted_indices = Vec::new();
            while !st.waiting_queue.is_empty() && st.running_batch.len() < self.max_batch_size {
                if let Some(mut req) = st.waiting_queue.pop_front() {
                    if req.cancelled.load(Ordering::Relaxed) || req.tx.is_closed() {
                        continue;
                    }
                    *req.timing.admitted_at.lock().unwrap() = Some(Instant::now());
                    req.state = "prefill";
                    if req.use_kv_cache {
                        req.kv_cache = Some(SequenceKVCache::new(
                            self.model.config.num_hidden_layers,
                            self.model.config.num_key_value_heads,
                            self.model.config.head_dim,
                            self.max_seq_len,
                        ));
                    }
                    let idx = st.running_batch.len();
                    st.running_batch.push(req);
                    newly_admitted_indices.push(idx);
                }
            }

            // 1. PREFILL newly admitted requests
            let mut finished_ids = Vec::new();
            for idx in newly_admitted_indices {
                let (prompt_ids, use_kv, req_id) = {
                    let r = &st.running_batch[idx];
                    (r.prompt_ids.clone(), r.use_kv_cache, r.request_id.clone())
                };
                let t0 = Instant::now();
                let logits = {
                    let r = &mut st.running_batch[idx];
                    self.model.prefill(
                        &prompt_ids,
                        if use_kv { r.kv_cache.as_mut() } else { None },
                    )
                };
                let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
                st.total_prompt_tokens += prompt_ids.len();

                let sampled = {
                    let r = &mut st.running_batch[idx];
                    sample_next_token(&logits, &r.sampling_params, &r.generated_ids, &mut r.rng, 5)
                };

                // Temporarily swap out active request to pass `&mut st` cleanly
                let mut req = std::mem::replace(
                    &mut st.running_batch[idx],
                    ActiveRequest {
                        request_id: String::new(),
                        prompt_ids: Vec::new(),
                        sampling_params: SamplingParams::default(),
                        use_kv_cache: false,
                        tx: mpsc::unbounded_channel().0,
                        cancelled: Arc::new(AtomicBool::new(true)),
                        timing: Arc::new(RequestTiming {
                            admitted_at: Mutex::new(None),
                            first_token_at: Mutex::new(None),
                            finished_at: Mutex::new(None),
                        }),
                        state: "placeholder",
                        kv_cache: None,
                        generated_ids: Vec::new(),
                        generated_text: String::new(),
                        finish_reason: None,
                        created_at: Instant::now(),
                        prefill_ms: 0.0,
                        first_token_at: None,
                        last_token_at: None,
                        finished_at: None,
                        itl_ms: Vec::new(),
                        rng: Rng64::new(1),
                    },
                );
                let done = self.apply_sampled_token(&mut req, sampled, step_ms, true, &mut st);
                st.running_batch[idx] = req;

                st.step_counter += 1;
                st.throughput_window.push_back((Instant::now(), 1));
                if st.throughput_window.len() > 200 {
                    st.throughput_window.pop_front();
                }
                let trace = StepTrace {
                    step_id: st.step_counter,
                    phase: "prefill".to_string(),
                    batch_size: 1,
                    request_ids: vec![req_id.clone()],
                    duration_ms: round2(step_ms),
                    tokens_generated: 1,
                    kv_cache_used_bytes: st.current_kv_bytes(),
                    queue_depth: st.waiting_queue.len(),
                };
                st.recent_steps.push_back(trace);
                if st.recent_steps.len() > 80 {
                    st.recent_steps.pop_front();
                }
                if done {
                    finished_ids.push(req_id);
                }
            }
            if !finished_ids.is_empty() {
                st.running_batch
                    .retain(|r| !finished_ids.contains(&r.request_id));
            }

            // 2. BATCHED DECODE for all active decoding sequences
            let decoding_indices: Vec<usize> = st
                .running_batch
                .iter()
                .enumerate()
                .filter(|(_, r)| r.state == "decoding")
                .map(|(i, _)| i)
                .collect();

            if decoding_indices.is_empty() {
                continue;
            }

            let t0 = Instant::now();
            let mut logits_map: HashMap<String, Vec<f32>> = HashMap::new();

            // Gather cached decode batch
            let cached_indices: Vec<usize> = decoding_indices
                .iter()
                .copied()
                .filter(|&i| st.running_batch[i].use_kv_cache)
                .collect();

            if !cached_indices.is_empty() {
                let mut token_ids = Vec::with_capacity(cached_indices.len());
                let mut positions = Vec::with_capacity(cached_indices.len());
                let mut req_ids = Vec::with_capacity(cached_indices.len());
                for &i in &cached_indices {
                    let r = &st.running_batch[i];
                    token_ids.push(*r.generated_ids.last().unwrap());
                    positions.push(r.prompt_ids.len() + r.generated_ids.len() - 1);
                    req_ids.push(r.request_id.clone());
                }

                // Collect mutable references to each active sequence's KV cache
                let mut cache_refs: Vec<&mut SequenceKVCache> = st
                    .running_batch
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| cached_indices.contains(i))
                    .map(|(_, r)| r.kv_cache.as_mut().unwrap())
                    .collect();

                let batch_logits = self
                    .model
                    .decode_batch(&token_ids, &positions, &mut cache_refs);
                for (rid, l) in req_ids.into_iter().zip(batch_logits.into_iter()) {
                    logits_map.insert(rid, l);
                }
            }

            // Uncached sequences (KV cache OFF)
            for &i in &decoding_indices {
                if !st.running_batch[i].use_kv_cache {
                    let r = &st.running_batch[i];
                    let mut full = r.prompt_ids.clone();
                    full.extend_from_slice(&r.generated_ids);
                    logits_map.insert(r.request_id.clone(), self.model.forward_no_cache(&full));
                }
            }

            let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut step_req_ids = Vec::with_capacity(decoding_indices.len());
            let mut decode_finished = Vec::new();

            // Sample and emit token events for each decoding sequence
            let mut batch_vec = std::mem::take(&mut st.running_batch);
            for &i in &decoding_indices {
                let req = &mut batch_vec[i];
                step_req_ids.push(req.request_id.clone());
                let logits = logits_map.remove(&req.request_id).unwrap();
                let sampled =
                    sample_next_token(&logits, &req.sampling_params, &req.generated_ids, &mut req.rng, 5);
                if self.apply_sampled_token(req, sampled, step_ms, false, &mut st) {
                    decode_finished.push(req.request_id.clone());
                }
            }
            // Immediately evict finished sequences and drop their KV caches!
            batch_vec.retain(|r| !decode_finished.contains(&r.request_id));
            st.running_batch = batch_vec;

            let dec_count = step_req_ids.len();
            st.step_counter += 1;
            st.throughput_window.push_back((Instant::now(), dec_count));
            if st.throughput_window.len() > 200 {
                st.throughput_window.pop_front();
            }
            let trace = StepTrace {
                step_id: st.step_counter,
                phase: "decode".to_string(),
                batch_size: dec_count,
                request_ids: step_req_ids,
                duration_ms: round2(step_ms),
                tokens_generated: dec_count,
                kv_cache_used_bytes: st.current_kv_bytes(),
                queue_depth: st.waiting_queue.len(),
            };
            st.recent_steps.push_back(trace);
            if st.recent_steps.len() > 80 {
                st.recent_steps.pop_front();
            }
        }
    }

    pub fn benchmark_kv_cache(&self, prompt_text: &str, num_tokens: usize) -> Value {
        let _comp = self.compute_lock.lock().unwrap();
        let prompt_ids = self.tokenizer.encode(prompt_text, true);
        let cap = self
            .max_seq_len
            .saturating_sub(prompt_ids.len() + 2)
            .max(4);
        let n_tok = num_tokens.clamp(4, cap);

        let greedy = SamplingParams {
            max_tokens: n_tok,
            temperature: 0.0,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        let mut rng = Rng64::new(1);

        // Path A: KV Cache ON
        let mut cache = SequenceKVCache::new(
            self.model.config.num_hidden_layers,
            self.model.config.num_key_value_heads,
            self.model.config.head_dim,
            self.max_seq_len,
        );
        let mut cached_ids = Vec::with_capacity(n_tok);
        let mut cached_step_ms = Vec::with_capacity(n_tok);

        let t0 = Instant::now();
        let logits = self.model.prefill(&prompt_ids, Some(&mut cache));
        cached_step_ms.push(round3(t0.elapsed().as_secs_f64() * 1000.0));
        cached_ids.push(sample_next_token(&logits, &greedy, &[], &mut rng, 1).token_id);

        for _ in 1..n_tok {
            let pos = prompt_ids.len() + cached_ids.len() - 1;
            let last = *cached_ids.last().unwrap();
            let ts = Instant::now();
            let mut caches = [&mut cache];
            let step_logits = self.model.decode_batch(&[last], &[pos], &mut caches);
            cached_step_ms.push(round3(ts.elapsed().as_secs_f64() * 1000.0));
            cached_ids.push(sample_next_token(&step_logits[0], &greedy, &[], &mut rng, 1).token_id);
        }

        // Path B: KV Cache OFF
        let mut uncached_ids = Vec::with_capacity(n_tok);
        let mut uncached_step_ms = Vec::with_capacity(n_tok);

        let t0 = Instant::now();
        let logits = self.model.forward_no_cache(&prompt_ids);
        uncached_step_ms.push(round3(t0.elapsed().as_secs_f64() * 1000.0));
        uncached_ids.push(sample_next_token(&logits, &greedy, &[], &mut rng, 1).token_id);

        for _ in 1..n_tok {
            let mut full = prompt_ids.clone();
            full.extend_from_slice(&uncached_ids);
            let ts = Instant::now();
            let step_logits = self.model.forward_no_cache(&full);
            uncached_step_ms.push(round3(ts.elapsed().as_secs_f64() * 1000.0));
            uncached_ids.push(sample_next_token(&step_logits, &greedy, &[], &mut rng, 1).token_id);
        }

        let cached_total: f64 = cached_step_ms.iter().sum();
        let uncached_total: f64 = uncached_step_ms.iter().sum();
        let cfg = &self.model.config;

        json!({
            "prompt_tokens": prompt_ids.len(),
            "generated_tokens": n_tok,
            "outputs_match": cached_ids == uncached_ids,
            "generated_text": self.tokenizer.decode(&cached_ids),
            "cached_step_ms": cached_step_ms,
            "uncached_step_ms": uncached_step_ms,
            "cached_total_ms": round2(cached_total),
            "uncached_total_ms": round2(uncached_total),
            "speedup": round2(uncached_total / cached_total.max(1e-6)),
            "kv_cache": {
                "used_bytes": cache.used_bytes(),
                "allocated_bytes": cache.allocated_bytes(),
                "used_kb": round2(cache.used_bytes() as f64 / 1024.0),
                "formula": format!(
                    "2 x {} layers x {} kv_heads x {} head_dim x {} tokens",
                    cfg.num_hidden_layers,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    prompt_ids.len() + n_tok - 1
                ),
            },
        })
    }

    pub fn current_step_id(&self) -> usize {
        self.state.0.lock().unwrap().step_counter
    }

    pub fn get_steps_after(&self, step_before: usize) -> Vec<Value> {
        let st = self.state.0.lock().unwrap();
        st.recent_steps
            .iter()
            .filter(|s| s.step_id > step_before)
            .map(|s| {
                json!({
                    "step_id": s.step_id,
                    "phase": s.phase,
                    "batch_size": s.batch_size,
                    "request_ids": s.request_ids,
                    "duration_ms": s.duration_ms,
                    "queue_depth": s.queue_depth,
                })
            })
            .collect()
    }

    pub fn get_metrics(&self) -> Value {
        let st = self.state.0.lock().unwrap();
        let now = Instant::now();

        let recent: Vec<(Instant, usize)> = st
            .throughput_window
            .iter()
            .copied()
            .filter(|(ts, _)| now.duration_since(*ts).as_secs_f64() <= 10.0)
            .collect();
        let rolling_tps = if recent.len() >= 2 {
            let span = recent
                .last()
                .unwrap()
                .0
                .duration_since(recent.first().unwrap().0)
                .as_secs_f64()
                .max(0.05);
            let toks: usize = recent.iter().map(|(_, n)| *n).sum();
            (toks as f64) / span
        } else {
            0.0
        };

        let avg_ttft = if st.completed_requests.is_empty() {
            0.0
        } else {
            st.completed_requests.iter().map(|c| c.ttft_ms).sum::<f64>()
                / (st.completed_requests.len() as f64)
        };
        let avg_itl = if st.completed_requests.is_empty() {
            0.0
        } else {
            st.completed_requests.iter().map(|c| c.avg_itl_ms).sum::<f64>()
                / (st.completed_requests.len() as f64)
        };

        let kv_used = st.current_kv_bytes();
        let kv_alloc: usize = st
            .running_batch
            .iter()
            .filter_map(|r| r.kv_cache.as_ref().map(|c| c.allocated_bytes()))
            .sum();

        let active_slots: Vec<Value> = st
            .running_batch
            .iter()
            .map(|r| {
                json!({
                    "request_id": r.request_id,
                    "state": r.state,
                    "prompt_tokens": r.prompt_ids.len(),
                    "generated_tokens": r.generated_ids.len(),
                    "max_tokens": r.sampling_params.max_tokens,
                    "use_kv_cache": r.use_kv_cache,
                    "kv_cache_kb": round2(r.kv_cache.as_ref().map(|c| c.used_bytes() as f64 / 1024.0).unwrap_or(0.0)),
                })
            })
            .collect();

        let waiting_queue: Vec<Value> = st
            .waiting_queue
            .iter()
            .map(|r| {
                json!({
                    "request_id": r.request_id,
                    "prompt_tokens": r.prompt_ids.len(),
                    "max_tokens": r.sampling_params.max_tokens,
                    "wait_ms": round2(now.duration_since(r.created_at).as_secs_f64() * 1000.0),
                })
            })
            .collect();

        let steps_len = st.recent_steps.len();
        let recent_steps: Vec<Value> = st
            .recent_steps
            .iter()
            .skip(steps_len.saturating_sub(32))
            .map(|s| {
                json!({
                    "step_id": s.step_id,
                    "phase": s.phase,
                    "batch_size": s.batch_size,
                    "request_ids": s.request_ids,
                    "duration_ms": s.duration_ms,
                    "tokens_generated": s.tokens_generated,
                    "kv_cache_kb": round2(s.kv_cache_used_bytes as f64 / 1024.0),
                    "queue_depth": s.queue_depth,
                })
            })
            .collect();

        let reqs_len = st.completed_requests.len();
        let recent_requests: Vec<Value> = st
            .completed_requests
            .iter()
            .skip(reqs_len.saturating_sub(12))
            .map(|c| {
                json!({
                    "request_id": c.request_id,
                    "prompt_tokens": c.prompt_tokens,
                    "completion_tokens": c.completion_tokens,
                    "use_kv_cache": c.use_kv_cache,
                    "ttft_ms": c.ttft_ms,
                    "avg_itl_ms": c.avg_itl_ms,
                    "total_ms": c.total_ms,
                    "tokens_per_sec": c.tokens_per_sec,
                    "finish_reason": c.finish_reason,
                })
            })
            .collect();

        let cfg = &self.model.config;
        json!({
            "model": {
                "name": self.served_model_name(),
                "mode": "rust-native",
                "device": "cpu",
                "dtype": "float32",
                "parameter_count": self.model.parameter_count(),
                "vocab_size": cfg.vocab_size,
                "num_layers": cfg.num_hidden_layers,
                "hidden_size": cfg.hidden_size,
                "num_attention_heads": cfg.num_attention_heads,
                "num_kv_heads": cfg.num_key_value_heads,
                "head_dim": cfg.head_dim,
                "max_seq_len": self.max_seq_len,
            },
            "scheduler": {
                "max_batch_size": self.max_batch_size,
                "active_batch_size": st.running_batch.len(),
                "queue_depth": st.waiting_queue.len(),
                "utilization_pct": round2((st.running_batch.len() as f64 / self.max_batch_size as f64) * 100.0),
                "total_steps": st.step_counter,
                "active_slots": active_slots,
                "waiting_queue": waiting_queue,
            },
            "kv_cache": {
                "used_bytes": kv_used,
                "allocated_bytes": kv_alloc,
                "used_kb": round2(kv_used as f64 / 1024.0),
                "allocated_kb": round2(kv_alloc as f64 / 1024.0),
            },
            "totals": {
                "uptime_sec": round2(self.started_at.elapsed().as_secs_f64()),
                "requests_served": st.total_requests_served,
                "prompt_tokens": st.total_prompt_tokens,
                "generated_tokens": st.total_generated_tokens,
                "rolling_tokens_per_sec": round2(rolling_tps),
                "avg_ttft_ms": round2(avg_ttft),
                "avg_itl_ms": round2(avg_itl),
            },
            "recent_steps": recent_steps,
            "recent_requests": recent_requests,
        })
    }
}
