#!/usr/bin/env python3
"""Train (or retrain) the zero-setup `tiny-gemma` educational checkpoint."""

from pathlib import Path
from gemma_server.config import DEFAULT_TINY_CHECKPOINT_DIR
from gemma_server.model.tiny_trainer import train_and_save_tiny_gemma


def main() -> None:
    out_dir = Path(DEFAULT_TINY_CHECKPOINT_DIR)
    config, tokenizer, loss = train_and_save_tiny_gemma(out_dir, steps=240, verbose=True)
    print(f"Done! Final training loss: {loss:.4f} | vocab={tokenizer.vocab_size} | layers={config.num_hidden_layers}")


if __name__ == "__main__":
    main()
