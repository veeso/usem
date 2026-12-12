"""Contrastive fine-tuning of the static rows."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from datasets import Dataset
from tokenizers import Tokenizer

from usem_embedded.embed import encode_ids, load_tokenizer
from usem_embedded.groups import stable_hash
from usem_embedded.pins import MIN_SIMILARITY, TRAIN_SEED
from usem_embedded.split import read_records

NegativeMode = Literal["none", "triplet", "margin"]


@dataclass(frozen=True)
class Recipe:
    """`negatives` says how the train negative commands enter the loss.

    `"none"` is the #88 recipe. `"triplet"` makes each pair a hard-negative
    triplet. `"margin"` adds a contrastive loss that pushes each negative
    below the routing threshold, at cosine distance `margin`.
    """

    lr: float
    epochs: int
    batch_size: int = 2048
    seed: int = TRAIN_SEED
    loss: str = "MultipleNegativesRankingLoss"
    sampler: str = "NO_DUPLICATES"
    negatives: NegativeMode = "none"
    margin: float = 1 - MIN_SIMILARITY


def training_pairs(dataset_dir: Path) -> Dataset:
    """Command to command of the same intent, and heading to passage, train split only.

    Negatives and general-English records take no part.
    """
    data = dataset_dir / "data"
    commands = [
        record
        for record in read_records(data / "commands.jsonl")
        if record["split"] == "train" and not record["negative"]
    ]
    intents: dict[str, list[dict]] = {}
    for command in commands:
        intents.setdefault(command["intent"], []).append(command)
    pairs = []
    for command in commands:
        others = [
            other
            for other in intents[command["intent"]]
            if other["family"] != command["family"]
        ]
        if others:
            partner = min(others, key=lambda o: stable_hash(command["id"] + o["id"]))
            pairs.append({"anchor": command["text"], "positive": partner["text"]})
    passages = {
        record["id"]: record["text"]
        for record in read_records(data / "passages.jsonl")
        if record["split"] == "train"
    }
    for query in read_records(data / "queries.jsonl"):
        if query["split"] == "train":
            pairs += [
                {"anchor": query["text"], "positive": passages[i]}
                for i in query["passage_ids"]
            ]
    return Dataset.from_list(pairs)


def negative_commands(dataset_dir: Path) -> list[dict]:
    """The train-split negative commands, sorted by `id`.

    Validation and test negatives never enter training.
    """
    records = read_records(dataset_dir / "data" / "commands.jsonl")
    return sorted(
        (r for r in records if r["split"] == "train" and r["negative"]),
        key=lambda record: record["id"],
    )


def training_triplets(dataset_dir: Path) -> Dataset:
    """Each training pair with one train negative command, chosen by a stable hash."""
    negatives = negative_commands(dataset_dir)
    return Dataset.from_list(
        [
            pair
            | {
                "negative": negatives[stable_hash(pair["anchor"]) % len(negatives)][
                    "text"
                ]
            }
            for pair in training_pairs(dataset_dir).to_list()
        ]
    )


def negative_pairs(dataset_dir: Path, per_negative: int = 2) -> Dataset:
    """Train negatives joined to train commands, labelled 0.0 for `ContrastiveLoss`."""
    positives = sorted(
        (
            r
            for r in read_records(dataset_dir / "data" / "commands.jsonl")
            if r["split"] == "train" and not r["negative"]
        ),
        key=lambda record: record["id"],
    )
    return Dataset.from_list(
        [
            {
                "sentence1": negative["text"],
                "sentence2": positives[
                    stable_hash(f"{negative['id']}:{k}") % len(positives)
                ]["text"],
                "label": 0.0,
            }
            for negative in negative_commands(dataset_dir)
            for k in range(per_negative)
        ]
    )


def training_data(dataset_dir: Path, recipe: Recipe) -> Dataset | dict[str, Dataset]:
    """The training data that `recipe.negatives` asks for."""
    match recipe.negatives:
        case "none":
            return training_pairs(dataset_dir)
        case "triplet":
            return training_triplets(dataset_dir)
        case "margin":
            return {
                "pairs": training_pairs(dataset_dir),
                "negatives": negative_pairs(dataset_dir),
            }


def check_data(data: Dataset | dict[str, Dataset], recipe: Recipe) -> None:
    """Refuses data that does not fit `recipe.negatives`."""
    is_dict = isinstance(data, dict)
    has_negative = not is_dict and "negative" in data.column_names
    if is_dict != (recipe.negatives == "margin"):
        raise ValueError(
            f"negatives={recipe.negatives!r} does not fit this data: "
            "a dict of datasets is only for the 'margin' mode"
        )
    if has_negative != (recipe.negatives == "triplet"):
        raise ValueError(
            f"negatives={recipe.negatives!r} does not fit this data: "
            "a 'negative' column is only for the 'triplet' mode"
        )


def fine_tune(
    tokenizer_json: Path,
    rows: np.ndarray,
    data: Dataset | dict[str, Dataset],
    recipe: Recipe,
    out: Path,
) -> np.ndarray:
    """Trains the rows and returns them as float32, with the `[UNK]` row untouched.

    Training runs on the CPU, so that the same seed gives the same rows.
    """
    check_data(data, recipe)
    import torch
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.base.sampler import BatchSamplers
    from sentence_transformers.sentence_transformer.losses import (
        ContrastiveLoss,
        MultipleNegativesRankingLoss,
    )
    from sentence_transformers.sentence_transformer.modules import StaticEmbedding
    from torch import nn
    from transformers import set_seed

    tokenizer, unk_id = load_tokenizer(tokenizer_json)

    class Inference(StaticEmbedding):
        """Tokenizes like esp-agent: `[UNK]` dropped, at most 512 pieces."""

        tokenizer: Tokenizer
        unk_id: int

        def preprocess(self, inputs, prompt=None, **kwargs):
            batch = [encode_ids(self, text) for text in inputs]
            offsets = np.cumsum([0] + [len(ids) for ids in batch[:-1]])
            return {
                "input_ids": torch.tensor(
                    [i for ids in batch for i in ids], dtype=torch.long
                ),
                "offsets": torch.from_numpy(offsets),
            }

    Inference.unk_id = unk_id
    set_seed(recipe.seed)
    module = Inference(tokenizer, embedding_weights=rows.astype(np.float32).copy())
    model = SentenceTransformer(modules=[module], device="cpu")
    arguments = SentenceTransformerTrainingArguments(
        output_dir=str(out),
        num_train_epochs=recipe.epochs,
        per_device_train_batch_size=recipe.batch_size,
        learning_rate=recipe.lr,
        seed=recipe.seed,
        data_seed=recipe.seed,
        batch_sampler=BatchSamplers(recipe.sampler.lower()),
        use_cpu=True,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        logging_strategy="no",
    )
    ranking = MultipleNegativesRankingLoss(model)
    loss: nn.Module | dict[str, nn.Module] = ranking
    if isinstance(data, dict):
        loss = {
            "pairs": ranking,
            "negatives": ContrastiveLoss(model, margin=recipe.margin),
        }
    SentenceTransformerTrainer(
        model=model, args=arguments, train_dataset=data, loss=loss
    ).train()
    trained = module.embedding.weight.detach().cpu().numpy().astype(np.float32)
    trained[unk_id] = rows[unk_id]
    return trained
