"""Contrastive fine-tuning of the static rows."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from datasets import Dataset
from tokenizers import Tokenizer

from usem_embedded.embed import encode_ids, load_tokenizer
from usem_embedded.groups import stable_hash
from usem_embedded.pins import TRAIN_SEED
from usem_embedded.split import read_records


@dataclass(frozen=True)
class Recipe:
    lr: float
    epochs: int
    batch_size: int = 2048
    seed: int = TRAIN_SEED
    loss: str = "MultipleNegativesRankingLoss"
    sampler: str = "NO_DUPLICATES"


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


def fine_tune(
    tokenizer_json: Path, rows: np.ndarray, pairs: Dataset, recipe: Recipe, out: Path
) -> np.ndarray:
    """Trains the rows and returns them as float32, with the `[UNK]` row untouched.

    Training runs on the CPU, so that the same seed gives the same rows.
    """
    import torch
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.base.sampler import BatchSamplers
    from sentence_transformers.sentence_transformer.losses import (
        MultipleNegativesRankingLoss,
    )
    from sentence_transformers.sentence_transformer.modules import StaticEmbedding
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
    SentenceTransformerTrainer(
        model=model,
        args=arguments,
        train_dataset=pairs,
        loss=MultipleNegativesRankingLoss(model),
    ).train()
    trained = module.embedding.weight.detach().cpu().numpy().astype(np.float32)
    trained[unk_id] = rows[unk_id]
    return trained
