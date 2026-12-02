"""Lightweight Gemma-style tokenizer with exact Gemma chat template formatting.

Used by the zero-setup `tiny-gemma` mode so the entire inference stack —
chat templating, tokenization, prefill, KV-cached decode, and streaming
detokenization — runs cleanly without requiring external Hugging Face downloads.

When running in `huggingface` mode (`GEMMA_MODE=huggingface`), the server uses
the official SentencePiece / Hugging Face tokenizer bundled with `google/gemma-*`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable


SPECIAL_TOKENS = [
    "<pad>",           # 0
    "<bos>",           # 1
    "<eos>",           # 2
    "<unk>",           # 3
    "<start_of_turn>", # 4
    "<end_of_turn>",   # 5
    "\n",              # 6
]

# Regex that splits text into special tokens, leading-space words, punctuation, or newlines
_TOKEN_PATTERN = re.compile(
    r"<pad>|<bos>|<eos>|<unk>|<start_of_turn>|<end_of_turn>|\n| ?[A-Za-z0-9_'-]+| ?[^\sA-Za-z0-9_'-]"
)


class TinyGemmaTokenizer:
    """Readable word/punctuation tokenizer with Gemma control tokens."""

    def __init__(self, vocab: list[str]) -> None:
        self.id_to_token: list[str] = list(vocab)
        self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.id_to_token)}

        self.pad_token_id = self.token_to_id["<pad>"]
        self.bos_token_id = self.token_to_id["<bos>"]
        self.eos_token_id = self.token_to_id["<eos>"]
        self.unk_token_id = self.token_to_id["<unk>"]
        self.start_of_turn_id = self.token_to_id["<start_of_turn>"]
        self.end_of_turn_id = self.token_to_id["<end_of_turn>"]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def stop_token_ids(self) -> set[int]:
        return {self.eos_token_id, self.end_of_turn_id}

    @classmethod
    def build_from_corpus(cls, texts: Iterable[str], max_vocab_size: int = 512) -> "TinyGemmaTokenizer":
        counts: dict[str, int] = {}
        for text in texts:
            for piece in _TOKEN_PATTERN.findall(text):
                if piece in SPECIAL_TOKENS:
                    continue
                counts[piece] = counts.get(piece, 0) + 1

        vocab = list(SPECIAL_TOKENS)
        # Ensure core chat-role tokens exist
        for required in ("user", "model", "system", " ", ".", ",", ":", "?", "!"):
            if required not in vocab:
                vocab.append(required)

        sorted_pieces = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        for piece, _ in sorted_pieces:
            if len(vocab) >= max_vocab_size:
                break
            if piece not in vocab:
                vocab.append(piece)
        return cls(vocab)

    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_bos else []
        for piece in _TOKEN_PATTERN.findall(text):
            if piece in self.token_to_id:
                ids.append(self.token_to_id[piece])
            elif piece.lower() in self.token_to_id:
                ids.append(self.token_to_id[piece.lower()])
            else:
                # Fallback: try stripping leading space
                stripped = piece.lstrip(" ")
                if stripped in self.token_to_id:
                    ids.append(self.token_to_id[stripped])
                elif stripped.lower() in self.token_to_id:
                    ids.append(self.token_to_id[stripped.lower()])
                else:
                    ids.append(self.unk_token_id)
        return ids

    def decode_token(self, token_id: int) -> str:
        if 0 <= token_id < len(self.id_to_token):
            tok = self.id_to_token[token_id]
            if tok in ("<pad>", "<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"):
                return ""
            if tok == "<unk>":
                return ""
            return tok
        return ""

    def token_label(self, token_id: int) -> str:
        """Raw printable label for UI token inspector (includes special tokens)."""
        if 0 <= token_id < len(self.id_to_token):
            return self.id_to_token[token_id]
        return f"<id:{token_id}>"

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            return "".join(self.decode_token(tid) for tid in token_ids)
        return "".join(self.token_label(tid) for tid in token_ids)

    def apply_chat_template(self, messages: list[dict[str, str]]) -> str:
        """Format chat messages using the official Gemma turn template."""
        parts: list[str] = []
        system_prefix = ""
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "").strip()
            if role == "system":
                system_prefix = f"{content}\n" if content else ""
                continue
            gemma_role = "model" if role == "assistant" else "user"
            if gemma_role == "user" and system_prefix:
                content = f"{system_prefix}{content}"
                system_prefix = ""
            parts.append(f"<start_of_turn>{gemma_role}\n{content}<end_of_turn>\n")
        parts.append("<start_of_turn>model\n")
        return "".join(parts)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"vocab": self.id_to_token}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TinyGemmaTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["vocab"])
