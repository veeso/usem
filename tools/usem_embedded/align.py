"""Rows of a language edition, aligned with the vectors of the English release."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from usem_embedded.embed import (
    ModelError,
    StaticTable,
    embed,
    encode_ids,
    load_tokenizer,
    sha256_file,
)
from usem_embedded.init import transfer_rows
from usem_embedded.pins import (
    MULTILINGUAL_SHA256,
    TRAIN_SEED,
)
from usem_embedded.split import read_records
from usem_embedded.vocab import VocabPlan

__all__ = [
    "AlignRecipe",
    "align_rows",
    "load_multilingual",
    "parallel_texts",
    "pieces_table",
    "start_rows",
]


@dataclass(frozen=True)
class AlignRecipe:
    """How the rows are trained to give a text the vector of its English original."""

    lr: float = 0.01
    epochs: int = 60
    batch_size: int = 512
    similarity_weight: float = 10.0
    ridge: float = 1.0
    seed: int = TRAIN_SEED


def load_multilingual(folder: Path, dim: int = 256) -> StaticTable:
    """Potion multilingual with its first `dim` columns and its own tokenizer.

    Its tokenizer is a Unigram one whose words start with `▁`, so `load_model`, which
    reads WordPiece only, cannot load it. Truncation, padding and special tokens are
    off, as in Rust. Checksums are verified, and the unknown token is `[UNK]`.
    """
    sums = {
        "model.safetensors": MULTILINGUAL_SHA256["model.safetensors"],
        "tokenizer.json": MULTILINGUAL_SHA256["tokenizer.json"],
    }
    for name, expected in sums.items():
        if sha256_file(folder / name) != expected:
            raise ModelError(f"checksum mismatch for {folder / name}")
    data = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    data["added_tokens"] = []
    data["post_processor"] = None
    data["truncation"] = None
    data["padding"] = None
    tokenizer = Tokenizer.from_str(json.dumps(data))
    table = load_file(folder / "model.safetensors")["embeddings"].astype(np.float32)
    if len(table) != tokenizer.get_vocab_size():
        raise ModelError(f"{folder} has {len(table)} rows for other tokens")
    unk_id = tokenizer.token_to_id("[UNK]")
    if unk_id is None:
        raise ModelError(f"{folder} has no [UNK] token")
    return StaticTable(tokenizer, table[:, :dim], unk_id)


def pieces_table(tokenizer_json: Path, multilingual: StaticTable) -> StaticTable:
    """Rows for the pieces of another WordPiece vocabulary, from Potion multilingual.

    A `##x` piece takes the row of the token `x` when it exists. Any other piece is
    split by the tokenizer of `multilingual` and takes the mean of the rows, without
    `[UNK]`, or zeros when nothing is left.
    """
    tokenizer, unk_id = load_tokenizer(tokenizer_json)
    known = multilingual.tokenizer.get_vocab()
    table = np.zeros(
        (tokenizer.get_vocab_size(), multilingual.table.shape[1]), dtype=np.float32
    )
    for token, index in tokenizer.get_vocab().items():
        continuation = token.startswith("##") and len(token) > 2
        body = token[2:] if continuation else token
        if continuation and body in known:
            table[index] = multilingual.table[known[body]]
            continue
        ids = encode_ids(multilingual, body)
        if ids:
            table[index] = multilingual.table[ids].mean(axis=0)
    return StaticTable(tokenizer, table, unk_id)


def parallel_texts(english: Path, dataset: Path) -> tuple[list[str], list[str]]:
    """English and translated `train` texts of the same ids, in the English order.

    Commands count with their negatives, as unlabelled text, then passages and
    heading queries.
    """
    ours: list[str] = []
    theirs: list[str] = []
    for name in ("commands", "passages", "queries"):
        translated = {
            record["id"]: record["text"]
            for record in read_records(dataset / "data" / f"{name}.jsonl")
            if record["split"] == "train"
        }
        for record in read_records(english / "data" / f"{name}.jsonl"):
            heading = record.get("origin", "heading") == "heading"
            if record["split"] == "train" and heading and record["id"] in translated:
                ours.append(record["text"])
                theirs.append(translated[record["id"]])
    return ours, theirs


def start_rows(
    plan: VocabPlan,
    pieces: StaticTable,
    tokenizer_json: Path,
    texts: Sequence[str],
    targets: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """The rows of `plan` mapped into the space of `targets` by a ridge regression.

    With `X` the embedded `texts` under the wide starting rows, `W` solves
    `(XᵀX + ridge·I) W = Xᵀ targets`, and the result is `rows @ W`.
    """
    rows = transfer_rows(plan, pieces)
    tokenizer, unk_id = load_tokenizer(tokenizer_json)
    x = embed(StaticTable(tokenizer, rows, unk_id), texts).astype(np.float64)
    wide = x.shape[1]
    w = np.linalg.solve(
        x.T @ x + ridge * np.eye(wide), x.T @ targets.astype(np.float64)
    )
    return (rows @ w).astype(np.float32)


def align_rows(
    tokenizer_json: Path,
    rows: np.ndarray,
    texts: Sequence[str],
    targets: np.ndarray,
    recipe: AlignRecipe,
) -> np.ndarray:
    """Adam on a mean `EmbeddingBag` until each text's vector nears its target.

    With `v` the normalized student vectors and `y` the targets, the loss is
    `mean(1 - v·y) + similarity_weight · mean((v vᵀ - y yᵀ)²)`. Texts without known
    tokens are left out, and the `[UNK]` row keeps its starting value. It runs on the
    CPU, so that one seed gives one result.
    """
    import torch

    tokenizer, unk_id = load_tokenizer(tokenizer_json)
    encoder = StaticTable(tokenizer, rows, unk_id)
    batches = [encode_ids(encoder, text) for text in texts]
    kept = [index for index, ids in enumerate(batches) if ids]
    if not kept:
        raise ValueError("no text has a known token")

    torch.manual_seed(recipe.seed)
    generator = torch.Generator().manual_seed(recipe.seed)
    bag = torch.nn.EmbeddingBag.from_pretrained(
        torch.tensor(rows, dtype=torch.float32), mode="mean", freeze=False
    )
    optimizer = torch.optim.Adam(bag.parameters(), lr=recipe.lr)
    goals = torch.tensor(targets, dtype=torch.float32)
    for _ in range(recipe.epochs):
        order = torch.randperm(len(kept), generator=generator).tolist()
        for start in range(0, len(order), recipe.batch_size):
            chosen = [kept[i] for i in order[start : start + recipe.batch_size]]
            flat = torch.tensor([i for c in chosen for i in batches[c]])
            offsets = torch.tensor(
                np.cumsum([0] + [len(batches[c]) for c in chosen[:-1]])
            )
            vectors = torch.nn.functional.normalize(bag(flat, offsets), dim=1)
            y = goals[chosen]
            loss = (1 - (vectors * y).sum(dim=1)).mean() + (
                recipe.similarity_weight * ((vectors @ vectors.T - y @ y.T) ** 2).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    result = bag.weight.detach().numpy().astype(np.float32)
    result[unk_id] = rows[unk_id]
    return result
