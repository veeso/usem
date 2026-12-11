"""Embed text the way esp-agent's Rust inference does.

Rust is the reference: BERT normalization and pre-tokenization, greedy WordPiece,
no special tokens, at most `MAX_TOKENS` pieces counted before `[UNK]` is dropped,
mean of the rows and L2 normalization.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from usem_embedded.pins import MAX_TOKENS


class ModelError(ValueError):
    """A model folder that esp-agent would not run as pinned."""


@dataclass(frozen=True)
class StaticTable:
    """A WordPiece tokenizer with its aligned float32 table (rows, dim)."""

    tokenizer: Tokenizer
    table: np.ndarray
    unk_id: int


class Encoder(Protocol):
    """What `encode_ids` needs from a model."""

    @property
    def tokenizer(self) -> Tokenizer: ...

    @property
    def unk_id(self) -> int: ...


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_model(
    model_dir: Path,
    model_sha256: str | None = None,
    tokenizer_sha256: str | None = None,
) -> StaticTable:
    """Loads a model folder, checking its checksums when given."""
    model_path = model_dir / "model.safetensors"
    tokenizer_path = model_dir / "tokenizer.json"
    for path, expected in (
        (model_path, model_sha256),
        (tokenizer_path, tokenizer_sha256),
    ):
        if expected is not None and sha256_file(path) != expected:
            raise ModelError(f"checksum mismatch for {path}")

    tokenizer, unk_id = load_tokenizer(tokenizer_path)
    table = load_file(model_path)["embeddings"].astype(np.float32)
    if len(table) != tokenizer.get_vocab_size():
        raise ModelError(
            f"{model_dir} has {len(table)} rows for {tokenizer.get_vocab_size()} tokens"
        )
    return StaticTable(tokenizer=tokenizer, table=table, unk_id=unk_id)


def load_tokenizer(path: Path) -> tuple[Tokenizer, int]:
    """The WordPiece tokenizer as Rust runs it, with the id of its unknown token."""
    data = json.loads(path.read_text(encoding="utf-8"))
    wordpiece = data["model"]
    if (
        wordpiece.get("type", "WordPiece") != "WordPiece"
        or "unk_token" not in wordpiece
    ):
        raise ModelError(f"{path} is not a WordPiece tokenizer")
    if wordpiece.get("continuing_subword_prefix") != "##":
        raise ModelError(f"{path} does not use the ## prefix")
    # Rust knows no special tokens: "[MASK]" in a text is a bracket, a word, a bracket.
    data["added_tokens"] = []
    data["post_processor"] = None
    data["truncation"] = None
    data["padding"] = None
    return Tokenizer.from_str(json.dumps(data)), wordpiece["vocab"][
        wordpiece["unk_token"]
    ]


def encode_ids(model: Encoder, text: str, keep_unk: bool = False) -> list[int]:
    ids = model.tokenizer.encode(text, add_special_tokens=False).ids[:MAX_TOKENS]
    return ids if keep_unk else [i for i in ids if i != model.unk_id]


def embed(model: StaticTable, texts: Sequence[str]) -> np.ndarray:
    vectors = np.zeros((len(texts), model.table.shape[1]), dtype=np.float32)
    for index, text in enumerate(texts):
        ids = encode_ids(model, text)
        if not ids:
            continue
        mean = model.table[ids].mean(axis=0)
        vectors[index] = mean / max(float(np.linalg.norm(mean)), 1e-12)
    return vectors


def known_token_ratio(model: StaticTable, text: str) -> float:
    ids = encode_ids(model, text, keep_unk=True)
    if not ids:
        return 0.0
    return sum(i != model.unk_id for i in ids) / len(ids)
