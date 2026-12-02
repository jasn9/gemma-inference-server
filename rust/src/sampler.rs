//! Sampling & decoding pipeline in pure Rust:
//! repetition penalty -> greedy / temperature -> top-k -> top-p (nucleus) -> multinomial.

use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub stop: Vec<String>,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 96,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.08,
            stop: Vec::new(),
            seed: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SampledToken {
    pub token_id: usize,
    pub prob: f32,
    pub top_candidates: Vec<(usize, f32)>,
}

/// Fast zero-dependency xorshift64* PRNG.
#[derive(Debug, Clone)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self { state: s }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            let e = (v - max_v).exp();
            probs[i] = e;
            sum += e;
        }
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    probs
}

fn top_n(probs: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    idx.truncate(k.min(probs.len()));
    idx.into_iter().map(|i| (i, probs[i])).collect()
}

pub fn sample_next_token(
    raw_logits: &[f32],
    params: &SamplingParams,
    generated_ids: &[usize],
    rng: &mut Rng64,
    top_n_inspect: usize,
) -> SampledToken {
    let mut work = raw_logits.to_vec();
    let v_size = work.len();

    // 1. Repetition penalty
    if params.repetition_penalty != 1.0 && !generated_ids.is_empty() {
        let seen: HashSet<usize> = generated_ids.iter().copied().collect();
        for tid in seen {
            if tid < v_size {
                let s = work[tid];
                work[tid] = if s < 0.0 {
                    s * params.repetition_penalty
                } else {
                    s / params.repetition_penalty
                };
            }
        }
    }

    // 2. Greedy decoding
    if params.temperature <= 0.0 {
        let probs = softmax(&work);
        let mut best_id = 0usize;
        let mut best_p = f32::NEG_INFINITY;
        for (i, &p) in probs.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_id = i;
            }
        }
        return SampledToken {
            token_id: best_id,
            prob: probs[best_id],
            top_candidates: top_n(&probs, top_n_inspect),
        };
    }

    // 3. Temperature scaling
    for v in &mut work {
        *v /= params.temperature;
    }

    // 4. Top-K filtering
    let mut order: Vec<usize> = (0..v_size).collect();
    order.sort_by(|&a, &b| work[b].total_cmp(&work[a]));

    let keep = if params.top_k > 0 && params.top_k < v_size {
        params.top_k
    } else {
        v_size
    };
    for &tid in &order[keep..] {
        work[tid] = f32::NEG_INFINITY;
    }

    // 5. Top-P (nucleus) filtering
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let probs_tmp = softmax(&work);
        let mut cum = 0.0f32;
        for (rank, &tid) in order[..keep].iter().enumerate() {
            if rank > 0 && cum > params.top_p {
                work[tid] = f32::NEG_INFINITY;
            }
            cum += probs_tmp[tid];
        }
    }

    let mut probs = softmax(&work);
    let total_p: f32 = probs.iter().sum();
    if !(total_p > 0.0) || !total_p.is_finite() {
        probs = softmax(raw_logits);
    }

    let r = rng.next_f32();
    let mut acc = 0.0f32;
    let mut chosen = order[0];
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            chosen = i;
            break;
        }
    }

    SampledToken {
        token_id: chosen,
        prob: probs[chosen],
        top_candidates: top_n(&probs, top_n_inspect),
    }
}
