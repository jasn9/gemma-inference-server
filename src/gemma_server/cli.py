"""Command-line entry point for starting the Gemma LLM Inference Server."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from gemma_server.api.server import create_app
from gemma_server.config import ServerConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemma-server",
        description="Run the educational Gemma LLM Inference Server.",
    )
    parser.add_argument(
        "--mode",
        choices=["tiny-gemma", "huggingface"],
        default=None,
        help="Model backend: 'tiny-gemma' (zero-setup pure PyTorch) or 'huggingface' (real google/gemma-*).",
    )
    parser.add_argument(
        "--model",
        dest="model_id",
        default=None,
        help="Hugging Face model ID when --mode=huggingface (e.g. google/gemma-3-270m-it or google/gemma-3-1b-it).",
    )
    parser.add_argument("--device", default=None, help="Torch device (cpu, cuda, mps).")
    parser.add_argument("--dtype", default=None, help="Precision (float32, bfloat16, float16).")
    parser.add_argument("--max-batch-size", type=int, default=None, help="Max concurrent sequences in decode batch.")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Maximum context length.")
    parser.add_argument("--host", default=None, help="Bind host (default 0.0.0.0).")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default 8000).")
    parser.add_argument(
        "--tiny-checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for tiny-gemma safetensors weights.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_parser().parse_args(argv)
    config = ServerConfig.from_env()

    if args.mode is not None:
        config.mode = args.mode
    if args.model_id is not None:
        config.model_id = args.model_id
    if args.device is not None:
        config.device = args.device
    if args.dtype is not None:
        config.dtype = args.dtype
    if args.max_batch_size is not None:
        config.max_batch_size = args.max_batch_size
    if args.max_seq_len is not None:
        config.max_seq_len = args.max_seq_len
    if args.host is not None:
        config.host = args.host
    if args.port is not None:
        config.port = args.port
    if args.tiny_checkpoint_dir is not None:
        config.tiny_checkpoint_dir = args.tiny_checkpoint_dir

    app = create_app(config)
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")


if __name__ == "__main__":
    main()
