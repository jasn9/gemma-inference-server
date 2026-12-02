//! From-scratch pure-Rust implementation of the Gemma Decoder-Only Transformer.
//!
//! Architectural parity with Python (`GemmaForCausalLM`) and C++20 (`GemmaModel`):
//! 1. Embeddings scaled by `sqrt(hidden_size)`
//! 2. `GemmaRMSNorm`: `(x / rms) * (1.0 + weight)`
//! 3. Rotary Positional Embeddings (RoPE)
//! 4. Grouped-Query Attention (GQA) with prefill & ragged batched KV-cache decode
//! 5. GeGLU MLP: `down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))`
//! 6. Tied LM head reusing `embed_tokens`

use crate::kv_cache::SequenceKVCache;
use crate::safetensors::SafeTensorsFile;
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct GemmaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub bos_token_id: usize,
    pub eos_token_id: usize,
    pub pad_token_id: usize,
}

impl GemmaConfig {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("Failed to read config.json {:?}: {e}", path.as_ref()))?;
        serde_json::from_str(&raw).map_err(|e| format!("Invalid config.json: {e}"))
    }
}

pub struct LayerWeights {
    pub input_layernorm: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

pub struct GemmaModel {
    pub config: GemmaConfig,
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    pub norm_weight: Vec<f32>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    const COEFF: f32 = 0.044715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).tanh())
}

fn linear_batch(x: &[f32], rows: usize, in_dim: usize, w: &[f32], out_dim: usize, out: &mut [f32]) {
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let yr = &mut out[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wo = &w[o * in_dim..(o + 1) * in_dim];
            let mut sum = 0.0f32;
            for k in 0..in_dim {
                sum += xr[k] * wo[k];
            }
            yr[o] = sum;
        }
    }
}

fn rms_norm(x: &[f32], rows: usize, dim: usize, weight: &[f32], eps: f32, out: &mut [f32]) {
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut out[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in xr {
            sq += v * v;
        }
        let inv_rms = 1.0 / (sq / (dim as f32) + eps).sqrt();
        for i in 0..dim {
            yr[i] = xr[i] * inv_rms * (1.0 + weight[i]);
        }
    }
}

impl GemmaModel {
    pub fn load<P: AsRef<Path>>(checkpoint_dir: P) -> Result<Self, String> {
        let dir = checkpoint_dir.as_ref();
        let config = GemmaConfig::load(dir.join("config.json"))?;
        let st = SafeTensorsFile::open(dir.join("model.safetensors"))?;

        let embed_tokens = st.load_f32("embed_tokens.weight")?;
        let norm_weight = st.load_f32("norm.weight")?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("layers.{i}.");
            layers.push(LayerWeights {
                input_layernorm: st.load_f32(&format!("{p}input_layernorm.weight"))?,
                q_proj: st.load_f32(&format!("{p}self_attn.q_proj.weight"))?,
                k_proj: st.load_f32(&format!("{p}self_attn.k_proj.weight"))?,
                v_proj: st.load_f32(&format!("{p}self_attn.v_proj.weight"))?,
                o_proj: st.load_f32(&format!("{p}self_attn.o_proj.weight"))?,
                post_attention_layernorm: st
                    .load_f32(&format!("{p}post_attention_layernorm.weight"))?,
                gate_proj: st.load_f32(&format!("{p}mlp.gate_proj.weight"))?,
                up_proj: st.load_f32(&format!("{p}mlp.up_proj.weight"))?,
                down_proj: st.load_f32(&format!("{p}mlp.down_proj.weight"))?,
            });
        }

        let (rope_cos, rope_sin) = Self::build_rope(&config);
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm_weight,
            rope_cos,
            rope_sin,
        })
    }

    pub fn build_rope(config: &GemmaConfig) -> (Vec<f32>, Vec<f32>) {
        let max_pos = config.max_position_embeddings;
        let d = config.head_dim;
        let half = d / 2;
        let mut cos = vec![0.0f32; max_pos * d];
        let mut sin = vec![0.0f32; max_pos * d];
        let inv_freq: Vec<f32> = (0..half)
            .map(|j| 1.0 / config.rope_theta.powf((2 * j) as f32 / (d as f32)))
            .collect();

        for pos in 0..max_pos {
            for j in 0..half {
                let angle = (pos as f32) * inv_freq[j];
                let c = angle.cos();
                let s = angle.sin();
                cos[pos * d + j] = c;
                cos[pos * d + j + half] = c;
                sin[pos * d + j] = s;
                sin[pos * d + j + half] = s;
            }
        }
        (cos, sin)
    }

    pub fn parameter_count(&self) -> usize {
        let layer_sum: usize = self
            .layers
            .iter()
            .map(|l| {
                l.input_layernorm.len()
                    + l.q_proj.len()
                    + l.k_proj.len()
                    + l.v_proj.len()
                    + l.o_proj.len()
                    + l.post_attention_layernorm.len()
                    + l.gate_proj.len()
                    + l.up_proj.len()
                    + l.down_proj.len()
            })
            .sum();
        self.embed_tokens.len() + self.norm_weight.len() + layer_sum
    }

    fn apply_rope_token(&self, vec: &mut [f32], num_heads: usize, pos: usize) {
        let d = self.config.head_dim;
        let half = d / 2;
        let c = &self.rope_cos[pos * d..(pos + 1) * d];
        let s = &self.rope_sin[pos * d..(pos + 1) * d];
        for h in 0..num_heads {
            let vh = &mut vec[h * d..(h + 1) * d];
            for j in 0..half {
                let x0 = vh[j];
                let x1 = vh[j + half];
                vh[j] = x0 * c[j] - x1 * s[j];
                vh[j + half] = x1 * c[j + half] + x0 * s[j + half];
            }
        }
    }

    /// Prefill prompt tokens in parallel and return logits `[vocab_size]` for the last prompt token.
    pub fn prefill(&self, prompt_ids: &[usize], mut cache: Option<&mut SequenceKVCache>) -> Vec<f32> {
        let t_len = prompt_ids.len();
        let h_dim = self.config.hidden_size;
        let i_dim = self.config.intermediate_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let d = self.config.head_dim;
        let groups = n_heads / n_kv;
        let scale = 1.0 / (d as f32).sqrt();
        let embed_scale = (h_dim as f32).sqrt();

        let mut hidden = vec![0.0f32; t_len * h_dim];
        for (t, &tid) in prompt_ids.iter().enumerate() {
            let clamped = tid.min(self.config.vocab_size - 1);
            let src = &self.embed_tokens[clamped * h_dim..(clamped + 1) * h_dim];
            let dst = &mut hidden[t * h_dim..(t + 1) * h_dim];
            for k in 0..h_dim {
                dst[k] = src[k] * embed_scale;
            }
        }

        let mut normed = vec![0.0f32; t_len * h_dim];
        let mut q = vec![0.0f32; t_len * n_heads * d];
        let mut k = vec![0.0f32; t_len * n_kv * d];
        let mut v = vec![0.0f32; t_len * n_kv * d];
        let mut attn_out = vec![0.0f32; t_len * n_heads * d];
        let mut proj_out = vec![0.0f32; t_len * h_dim];
        let mut gate = vec![0.0f32; t_len * i_dim];
        let mut up = vec![0.0f32; t_len * i_dim];
        let mut scores = vec![0.0f32; t_len];

        for (l_idx, lw) in self.layers.iter().enumerate() {
            rms_norm(
                &hidden,
                t_len,
                h_dim,
                &lw.input_layernorm,
                self.config.rms_norm_eps,
                &mut normed,
            );
            linear_batch(&normed, t_len, h_dim, &lw.q_proj, n_heads * d, &mut q);
            linear_batch(&normed, t_len, h_dim, &lw.k_proj, n_kv * d, &mut k);
            linear_batch(&normed, t_len, h_dim, &lw.v_proj, n_kv * d, &mut v);

            for t in 0..t_len {
                self.apply_rope_token(&mut q[t * n_heads * d..(t + 1) * n_heads * d], n_heads, t);
                self.apply_rope_token(&mut k[t * n_kv * d..(t + 1) * n_kv * d], n_kv, t);
            }

            if let Some(ref mut kv) = cache {
                kv.append(l_idx, &k, &v, t_len);
            }

            attn_out.fill(0.0);
            for t in 0..t_len {
                for h in 0..n_heads {
                    let kv_h = h / groups;
                    let q_vec = &q[(t * n_heads + h) * d..(t * n_heads + h + 1) * d];

                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let k_vec = &k[(s * n_kv + kv_h) * d..(s * n_kv + kv_h + 1) * d];
                        let mut dot = 0.0f32;
                        for j in 0..d {
                            dot += q_vec[j] * k_vec[j];
                        }
                        let sc = dot * scale;
                        scores[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }

                    let mut denom = 0.0f32;
                    for s in 0..=t {
                        scores[s] = (scores[s] - max_s).exp();
                        denom += scores[s];
                    }
                    let inv_denom = 1.0 / denom;

                    let out_vec = &mut attn_out[(t * n_heads + h) * d..(t * n_heads + h + 1) * d];
                    for s in 0..=t {
                        let w_att = scores[s] * inv_denom;
                        let v_vec = &v[(s * n_kv + kv_h) * d..(s * n_kv + kv_h + 1) * d];
                        for j in 0..d {
                            out_vec[j] += w_att * v_vec[j];
                        }
                    }
                }
            }

            linear_batch(&attn_out, t_len, n_heads * d, &lw.o_proj, h_dim, &mut proj_out);
            for idx in 0..t_len * h_dim {
                hidden[idx] += proj_out[idx];
            }

            rms_norm(
                &hidden,
                t_len,
                h_dim,
                &lw.post_attention_layernorm,
                self.config.rms_norm_eps,
                &mut normed,
            );
            linear_batch(&normed, t_len, h_dim, &lw.gate_proj, i_dim, &mut gate);
            linear_batch(&normed, t_len, h_dim, &lw.up_proj, i_dim, &mut up);
            for idx in 0..t_len * i_dim {
                gate[idx] = gelu_tanh(gate[idx]) * up[idx];
            }
            linear_batch(&gate, t_len, i_dim, &lw.down_proj, h_dim, &mut proj_out);
            for idx in 0..t_len * h_dim {
                hidden[idx] += proj_out[idx];
            }
        }

        let mut last_normed = vec![0.0f32; h_dim];
        rms_norm(
            &hidden[(t_len - 1) * h_dim..t_len * h_dim],
            1,
            h_dim,
            &self.norm_weight,
            self.config.rms_norm_eps,
            &mut last_normed,
        );
        let mut logits = vec![0.0f32; self.config.vocab_size];
        linear_batch(
            &last_normed,
            1,
            h_dim,
            &self.embed_tokens,
            self.config.vocab_size,
            &mut logits,
        );
        logits
    }

    /// Batched decode step across `B` active sequences (1 token each, ragged KV cache lengths).
    pub fn decode_batch(
        &self,
        token_ids: &[usize],
        positions: &[usize],
        caches: &mut [&mut SequenceKVCache],
    ) -> Vec<Vec<f32>> {
        let b_size = token_ids.len();
        let h_dim = self.config.hidden_size;
        let i_dim = self.config.intermediate_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let d = self.config.head_dim;
        let groups = n_heads / n_kv;
        let scale = 1.0 / (d as f32).sqrt();
        let embed_scale = (h_dim as f32).sqrt();

        let mut hidden = vec![0.0f32; b_size * h_dim];
        for (b, &tid) in token_ids.iter().enumerate() {
            let clamped = tid.min(self.config.vocab_size - 1);
            let src = &self.embed_tokens[clamped * h_dim..(clamped + 1) * h_dim];
            let dst = &mut hidden[b * h_dim..(b + 1) * h_dim];
            for k in 0..h_dim {
                dst[k] = src[k] * embed_scale;
            }
        }

        let mut normed = vec![0.0f32; b_size * h_dim];
        let mut q = vec![0.0f32; b_size * n_heads * d];
        let mut k = vec![0.0f32; b_size * n_kv * d];
        let mut v = vec![0.0f32; b_size * n_kv * d];
        let mut attn_out = vec![0.0f32; b_size * n_heads * d];
        let mut proj_out = vec![0.0f32; b_size * h_dim];
        let mut gate = vec![0.0f32; b_size * i_dim];
        let mut up = vec![0.0f32; b_size * i_dim];

        for (l_idx, lw) in self.layers.iter().enumerate() {
            rms_norm(
                &hidden,
                b_size,
                h_dim,
                &lw.input_layernorm,
                self.config.rms_norm_eps,
                &mut normed,
            );
            linear_batch(&normed, b_size, h_dim, &lw.q_proj, n_heads * d, &mut q);
            linear_batch(&normed, b_size, h_dim, &lw.k_proj, n_kv * d, &mut k);
            linear_batch(&normed, b_size, h_dim, &lw.v_proj, n_kv * d, &mut v);

            attn_out.fill(0.0);
            for b in 0..b_size {
                let qb = &mut q[b * n_heads * d..(b + 1) * n_heads * d];
                let kb = &mut k[b * n_kv * d..(b + 1) * n_kv * d];
                let vb = &v[b * n_kv * d..(b + 1) * n_kv * d];

                self.apply_rope_token(qb, n_heads, positions[b]);
                self.apply_rope_token(kb, n_kv, positions[b]);

                let total_len = caches[b].append(l_idx, kb, vb, 1);
                let mut scores = vec![0.0f32; total_len];

                for h in 0..n_heads {
                    let kv_h = h / groups;
                    let q_vec = &qb[h * d..(h + 1) * d];
                    let k_base = caches[b].k_head_slice(l_idx, kv_h);
                    let v_base = caches[b].v_head_slice(l_idx, kv_h);

                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..total_len {
                        let k_vec = &k_base[s * d..(s + 1) * d];
                        let mut dot = 0.0f32;
                        for j in 0..d {
                            dot += q_vec[j] * k_vec[j];
                        }
                        let sc = dot * scale;
                        scores[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }

                    let mut denom = 0.0f32;
                    for s in 0..total_len {
                        scores[s] = (scores[s] - max_s).exp();
                        denom += scores[s];
                    }
                    let inv_denom = 1.0 / denom;

                    let out_vec = &mut attn_out[(b * n_heads + h) * d..(b * n_heads + h + 1) * d];
                    for s in 0..total_len {
                        let w_att = scores[s] * inv_denom;
                        let v_vec = &v_base[s * d..(s + 1) * d];
                        for j in 0..d {
                            out_vec[j] += w_att * v_vec[j];
                        }
                    }
                }
            }

            linear_batch(&attn_out, b_size, n_heads * d, &lw.o_proj, h_dim, &mut proj_out);
            for idx in 0..b_size * h_dim {
                hidden[idx] += proj_out[idx];
            }

            rms_norm(
                &hidden,
                b_size,
                h_dim,
                &lw.post_attention_layernorm,
                self.config.rms_norm_eps,
                &mut normed,
            );
            linear_batch(&normed, b_size, h_dim, &lw.gate_proj, i_dim, &mut gate);
            linear_batch(&normed, b_size, h_dim, &lw.up_proj, i_dim, &mut up);
            for idx in 0..b_size * i_dim {
                gate[idx] = gelu_tanh(gate[idx]) * up[idx];
            }
            linear_batch(&gate, b_size, i_dim, &lw.down_proj, h_dim, &mut proj_out);
            for idx in 0..b_size * h_dim {
                hidden[idx] += proj_out[idx];
            }
        }

        rms_norm(
            &hidden,
            b_size,
            h_dim,
            &self.norm_weight,
            self.config.rms_norm_eps,
            &mut normed,
        );
        let mut flat_logits = vec![0.0f32; b_size * self.config.vocab_size];
        linear_batch(
            &normed,
            b_size,
            h_dim,
            &self.embed_tokens,
            self.config.vocab_size,
            &mut flat_logits,
        );

        (0..b_size)
            .map(|b| {
                flat_logits[b * self.config.vocab_size..(b + 1) * self.config.vocab_size].to_vec()
            })
            .collect()
    }

    pub fn forward_no_cache(&self, full_ids: &[usize]) -> Vec<f32> {
        self.prefill(full_ids, None)
    }
}
