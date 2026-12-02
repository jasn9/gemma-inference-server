//! CLI entry point for the Rust Gemma LLM Inference Server.

use gemma_server_rs::gemma::GemmaModel;
use gemma_server_rs::scheduler::ContinuousBatchingEngine;
use gemma_server_rs::server::{build_router, AppState};
use gemma_server_rs::tokenizer::TinyGemmaTokenizer;

use std::env;
use std::path::PathBuf;

#[tokio::main]
async fn main() {
    let mut checkpoint_dir = PathBuf::from("checkpoints/tiny-gemma");
    let mut web_dir = PathBuf::from("web");
    let mut host = "0.0.0.0".to_string();
    let mut port: u16 = 8002;
    let mut max_batch_size: usize = 4;
    let mut max_seq_len: usize = 512;

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--checkpoint" => {
                i += 1;
                checkpoint_dir = PathBuf::from(&args[i]);
            }
            "--web-dir" => {
                i += 1;
                web_dir = PathBuf::from(&args[i]);
            }
            "--host" => {
                i += 1;
                host = args[i].clone();
            }
            "--port" => {
                i += 1;
                port = args[i].parse().expect("invalid --port");
            }
            "--max-batch-size" => {
                i += 1;
                max_batch_size = args[i].parse().expect("invalid --max-batch-size");
            }
            "--max-seq-len" => {
                i += 1;
                max_seq_len = args[i].parse().expect("invalid --max-seq-len");
            }
            "--help" | "-h" => {
                println!(
                    "Usage: gemma-server-rs [options]\n  \
                     --checkpoint <dir>      Checkpoint dir (default: checkpoints/tiny-gemma)\n  \
                     --web-dir <dir>         Shared web UI dir (default: web)\n  \
                     --host <ip>             Bind host (default: 0.0.0.0)\n  \
                     --port <port>           Bind port (default: 8002)\n  \
                     --max-batch-size <n>    Max concurrent batch slots (default: 4)\n  \
                     --max-seq-len <n>       Max sequence length (default: 512)"
                );
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let model = GemmaModel::load(&checkpoint_dir).unwrap_or_else(|e| {
        eprintln!("[gemma-server-rs] failed to load model from {:?}: {e}", checkpoint_dir);
        std::process::exit(1);
    });
    let tokenizer = TinyGemmaTokenizer::load(checkpoint_dir.join("tokenizer.json"))
        .unwrap_or_else(|e| {
            eprintln!("[gemma-server-rs] failed to load tokenizer: {e}");
            std::process::exit(1);
        });

    let param_count = model.parameter_count();
    let engine = ContinuousBatchingEngine::new(model, tokenizer, max_batch_size, max_seq_len);
    let app = build_router(AppState {
        engine: engine.clone(),
        web_dir,
    });

    let addr = format!("{host}:{port}");
    println!(
        "[gemma-server-rs] listening on http://{addr} | params={param_count} | max_batch_size={max_batch_size}"
    );
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .expect("failed to bind TCP listener");
    axum::serve(listener, app).await.expect("server error");
    engine.stop();
}
