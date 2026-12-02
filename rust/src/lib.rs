//! Educational Rust LLM inference engine for Gemma models.

pub mod gemma;
pub mod kv_cache;
pub mod safetensors;
pub mod sampler;
pub mod scheduler;
pub mod server;
pub mod tokenizer;

#[cfg(test)]
mod tests {
    use crate::gemma::{GemmaConfig, GemmaModel, LayerWeights};
    use crate::kv_cache::SequenceKVCache;
    use crate::sampler::{sample_next_token, Rng64, SamplingParams};
    use crate::scheduler::ContinuousBatchingEngine;
    use crate::tokenizer::{ChatMessage, TinyGemmaTokenizer};
    use std::path::Path;

    fn assert_allclose(a: &[f32], b: &[f32], atol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let diff = (x - y).abs();
            assert!(
                diff <= atol,
                "Mismatch at index {i}: {x} vs {y} (diff={diff})"
            );
        }
    }

    fn build_random_tiny_model() -> GemmaModel {
        let config = GemmaConfig {
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
        };
        let mut rng = Rng64::new(42);
        let mut rand_vec = |n: usize| -> Vec<f32> {
            (0..n).map(|_| (rng.next_f32() - 0.5) * 0.1).collect()
        };

        let embed_tokens = rand_vec(config.vocab_size * config.hidden_size);
        let norm_weight = vec![0.0f32; config.hidden_size];
        let mut layers = Vec::new();
        for _ in 0..config.num_hidden_layers {
            layers.push(LayerWeights {
                input_layernorm: vec![0.0f32; config.hidden_size],
                q_proj: rand_vec(config.num_attention_heads * config.head_dim * config.hidden_size),
                k_proj: rand_vec(config.num_key_value_heads * config.head_dim * config.hidden_size),
                v_proj: rand_vec(config.num_key_value_heads * config.head_dim * config.hidden_size),
                o_proj: rand_vec(config.hidden_size * config.num_attention_heads * config.head_dim),
                post_attention_layernorm: vec![0.0f32; config.hidden_size],
                gate_proj: rand_vec(config.intermediate_size * config.hidden_size),
                up_proj: rand_vec(config.intermediate_size * config.hidden_size),
                down_proj: rand_vec(config.hidden_size * config.intermediate_size),
            });
        }
        let (rope_cos, rope_sin) = GemmaModel::build_rope(&config);
        GemmaModel {
            config,
            embed_tokens,
            layers,
            norm_weight,
            rope_cos,
            rope_sin,
        }
    }

    #[test]
    fn test_kv_cache_matches_full_forward_pass() {
        let model = build_random_tiny_model();
        let prompt = vec![1, 7, 12, 5, 19];
        let extra = vec![23, 8, 31, 4];

        let mut cache = SequenceKVCache::new(2, 2, 8, 64);
        let prefill_logits = model.prefill(&prompt, Some(&mut cache));
        let ref_prefill = model.forward_no_cache(&prompt);
        assert_allclose(&prefill_logits, &ref_prefill, 1e-4);

        let mut running = prompt.clone();
        for tok in extra {
            let pos = running.len();
            let mut caches = [&mut cache];
            let step_logits = model.decode_batch(&[tok], &[pos], &mut caches);
            running.push(tok);
            let ref_logits = model.forward_no_cache(&running);
            assert_allclose(&step_logits[0], &ref_logits, 1e-4);
        }
    }

    #[test]
    fn test_ragged_batched_decode_matches_individual_sequences() {
        let model = build_random_tiny_model();
        let mut seq_a = vec![1, 5, 9, 14];
        let mut seq_b = vec![1, 20, 3, 8, 17, 22, 11];
        let (next_a, next_b) = (30, 41);

        let mut cache_a = SequenceKVCache::new(2, 2, 8, 64);
        let mut cache_b = SequenceKVCache::new(2, 2, 8, 64);
        model.prefill(&seq_a, Some(&mut cache_a));
        model.prefill(&seq_b, Some(&mut cache_b));

        let mut caches = [&mut cache_a, &mut cache_b];
        let batch = model.decode_batch(&[next_a, next_b], &[seq_a.len(), seq_b.len()], &mut caches);

        seq_a.push(next_a);
        seq_b.push(next_b);
        assert_allclose(&batch[0], &model.forward_no_cache(&seq_a), 1e-4);
        assert_allclose(&batch[1], &model.forward_no_cache(&seq_b), 1e-4);
    }

    #[test]
    fn test_sampling_strategies() {
        let logits = vec![0.1, 2.5, 1.0, 5.0, -1.0, 3.2];
        let mut rng = Rng64::new(123);

        let greedy = SamplingParams {
            temperature: 0.0,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        assert_eq!(sample_next_token(&logits, &greedy, &[], &mut rng, 3).token_id, 3);

        let top1 = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        assert_eq!(sample_next_token(&logits, &top1, &[], &mut rng, 3).token_id, 3);

        let pen = SamplingParams {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..Default::default()
        };
        assert_eq!(sample_next_token(&logits, &pen, &[3], &mut rng, 3).token_id, 5);
    }

    #[tokio::test]
    async fn test_shared_checkpoint_generation_and_kv_benchmark() {
        let ckpt = if Path::new("checkpoints/tiny-gemma/model.safetensors").exists() {
            Path::new("checkpoints/tiny-gemma")
        } else if Path::new("../checkpoints/tiny-gemma/model.safetensors").exists() {
            Path::new("../checkpoints/tiny-gemma")
        } else {
            return;
        };

        let model = GemmaModel::load(ckpt).expect("load shared safetensors checkpoint");
        let tokenizer = TinyGemmaTokenizer::load(ckpt.join("tokenizer.json")).expect("load tokenizer");
        let engine = ContinuousBatchingEngine::new(model, tokenizer, 3, 256);

        let prompt = engine.tokenizer.apply_chat_template(&[ChatMessage {
            role: "user".into(),
            content: "What is prefill vs decode in LLM inference?".into(),
        }]);
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 32,
            ..Default::default()
        };
        let mut sub = engine.submit(&prompt, params, true, None);
        let mut out = String::new();
        while let Some(ev) = sub.rx.recv().await {
            if ev.finished {
                break;
            }
            out.push_str(&ev.text_delta);
        }
        assert!(out.contains("Prefill") || out.contains("prefill"), "got: {out}");

        let bench = engine.benchmark_kv_cache(&prompt, 16);
        assert_eq!(bench["outputs_match"].as_bool(), Some(true));
        engine.stop();
    }
}
