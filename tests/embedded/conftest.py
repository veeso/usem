import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from usem_embedded.vocab import VocabPlan

TINY_VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "a",
    "b",
    "e",
    "l",
    "m",
    "p",
    "##a",
    "##b",
    "##e",
    "##l",
    "##m",
    "##p",
    "lamp",
    "##s",
    "dim",
]


def tiny_tokenizer() -> Tokenizer:
    vocab = {token: index for index, token in enumerate(TINY_VOCAB)}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    return tokenizer


@pytest.fixture
def tiny_model(tmp_path: Path) -> Path:
    folder = tmp_path / "tiny"
    folder.mkdir()
    tiny_tokenizer().save(str(folder / "tokenizer.json"))
    table = np.array(
        [[i, 1, -i, 0.5] for i in range(len(TINY_VOCAB))], dtype=np.float32
    )
    table[0] = 0
    save_file({"embeddings": table}, folder / "model.safetensors")
    return folder


TWAI = "esp-idf-docs:docs/en/api-reference/peripherals/twai.rst"


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def command(id: str, text: str, split: str) -> dict:
    return {
        "id": id,
        "text": text,
        "split": split,
        "sector": "robotics",
        "intent": "robot-move",
        "group": id,
        "negative": False,
    }


def passage(id: str, document: str, text: str, split: str) -> dict:
    return {
        "id": id,
        "document": document,
        "text": text,
        "split": split,
        "sector": "robotics",
    }


def query(id: str, text: str, passage_ids: list[str], split: str) -> dict:
    return {
        "id": id,
        "text": text,
        "passage_ids": passage_ids,
        "split": split,
        "sector": "robotics",
        "origin": "drafted",
    }


def write_dataset(tmp_path: Path) -> Path:
    """Train has `uart2`; test has `uart2`, `gpio12` and the reserved `rover-9`."""
    data = tmp_path / "data"
    write_jsonl(
        data / "commands.jsonl",
        [
            command("cmd-train", "set uart2 low", "train"),
            command("cmd-rover", "move rover-9 forward", "test"),
            command("cmd-gpio", "set gpio12 high", "test"),
            command("cmd-uart", "set uart2 high", "test"),
            command("cmd-val", "set the lamp dim", "validation"),
        ],
    )
    write_jsonl(
        data / "passages.jsonl",
        [
            passage("p-train", "docs:motor.rst", "the motor reads uart2", "train"),
            passage("p-twai", TWAI, "the can bus", "test"),
            passage("p-other", "docs:other.rst", "the valve", "test"),
        ],
    )
    write_jsonl(
        data / "queries.jsonl",
        [
            query("q-twai", "how do I start the can bus", ["p-twai"], "test"),
            query("q-other", "what does the valve do", ["p-other"], "test"),
        ],
    )
    write_jsonl(
        data / "general.jsonl",
        [
            {
                "id": "g1",
                "question": "what is a lamp",
                "paragraph": "a lamp",
                "split": "test",
            }
        ],
    )
    write_jsonl(
        data / "general_paragraphs.jsonl", [{"paragraph": "a lamp", "split": "test"}]
    )
    families = tmp_path / "authored" / "families.yaml"
    families.parent.mkdir()
    families.write_text(
        yaml.safe_dump(
            {
                "intents": [
                    {
                        "name": "robot-move",
                        "sector": "robotics",
                        "templates": ["move {robot} forward"],
                        "slots": {"robot": ["the rover"]},
                        "reserved": {"robot": ["Rover-9"]},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def fake_teacher(tokens):
    """A deterministic 16-wide vector per token, so PCA has something to reduce."""
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(16,))
    return np.stack(
        [basis * (i + 1) + rng.normal(size=16) for i, _ in enumerate(tokens)]
    )


def plan_of(tokens):
    return VocabPlan(
        tokens=tuple(tokens),
        source_ids=(None,) * len(tokens),
        ranks=tuple(range(len(tokens))),
        stats={},
    )


@pytest.fixture
def run_cli(monkeypatch):
    from usem_embedded.cli import main

    def run(command, **options):
        argv = ["usem-embedded", command]
        for name, value in options.items():
            argv.append("--" + name.replace("_", "-"))
            argv.extend(map(str, value if isinstance(value, list) else [value]))
        monkeypatch.setattr("sys.argv", argv)
        main()

    return run
