import json

import numpy as np
import pytest
from datasets import Dataset

from usem_embedded.embed import StaticTable, embed, load_model
from usem_embedded.train import (
    Recipe,
    fine_tune,
    negative_commands,
    negative_pairs,
    training_data,
    training_pairs,
    training_triplets,
)


def write_records(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def command(text, intent, family, split="train", negative=False):
    return {
        "id": text,
        "text": text,
        "intent": intent,
        "family": family,
        "split": split,
        "negative": negative,
    }


def test_pairs_use_train_only_and_no_negatives(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_records(
        data / "commands.jsonl",
        [
            command("start the pump", "start", "start:00"),
            command("start the fan", "start", "start:00"),
            command("run the pump", "start", "start:01"),
            command("fire up the pump", "start", "start:02", split="test"),
            command("order coffee", "start", "negative:1", negative=True),
            command("halt now", "stop", "stop:00"),
        ],
    )
    write_records(
        data / "passages.jsonl",
        [
            {"id": "p1", "text": "wiring text", "split": "train"},
            {"id": "p2", "text": "held out text", "split": "test"},
        ],
    )
    write_records(
        data / "queries.jsonl",
        [
            {
                "text": "Wiring",
                "passage_ids": ["p1"],
                "split": "train",
                "origin": "heading",
            },
            {
                "text": "held?",
                "passage_ids": ["p2"],
                "split": "test",
                "origin": "drafted",
            },
        ],
    )
    write_records(
        data / "general.jsonl",
        [{"question": "who?", "paragraph": "someone", "split": "train"}],
    )

    pairs = training_pairs(tmp_path).to_list()

    texts = {text for pair in pairs for text in pair.values()}
    assert texts == {
        "start the pump",
        "start the fan",
        "run the pump",
        "Wiring",
        "wiring text",
    }
    family = {"start the pump": 0, "start the fan": 0, "run the pump": 1}
    commands = [pair for pair in pairs if pair["anchor"] != "Wiring"]
    assert len(commands) == 3
    assert all(family[p["anchor"]] != family[p["positive"]] for p in commands)


def write_negative_dataset(root):
    data = root / "data"
    data.mkdir()
    write_records(
        data / "commands.jsonl",
        [
            command("start the pump", "start", "start:00"),
            command("run the pump", "start", "start:01"),
            command("halt the pump", "stop", "stop:00"),
            command("stop the pump", "stop", "stop:01"),
            command("order coffee", "none", "negative:1", negative=True),
            command("book a flight", "none", "negative:2", negative=True),
            command("sing a song", "none", "negative:3", split="test", negative=True),
        ],
    )
    write_records(
        data / "passages.jsonl", [{"id": "p1", "text": "wiring text", "split": "train"}]
    )
    write_records(
        data / "queries.jsonl",
        [
            {
                "text": "Wiring",
                "passage_ids": ["p1"],
                "split": "train",
                "origin": "heading",
            }
        ],
    )
    return root


def test_negative_commands_are_train_only_and_sorted(tmp_path):
    negatives = negative_commands(write_negative_dataset(tmp_path))
    assert [n["text"] for n in negatives] == ["book a flight", "order coffee"]


def test_triplets_give_every_pair_a_train_negative(tmp_path):
    root = write_negative_dataset(tmp_path)
    triplets = training_triplets(root).to_list()
    pairs = training_pairs(root).to_list()
    assert [(t["anchor"], t["positive"]) for t in triplets] == [
        (p["anchor"], p["positive"]) for p in pairs
    ]
    assert {t["negative"] for t in triplets} <= {"book a flight", "order coffee"}
    assert training_triplets(root).to_list() == triplets  # stable choice


def test_negative_pairs_join_train_negatives_to_train_commands(tmp_path):
    rows = negative_pairs(write_negative_dataset(tmp_path)).to_list()
    assert len(rows) == 2 * 2
    assert {r["sentence1"] for r in rows} == {"book a flight", "order coffee"}
    assert {r["sentence2"] for r in rows} <= {
        "start the pump",
        "run the pump",
        "halt the pump",
        "stop the pump",
    }
    assert {r["label"] for r in rows} == {0.0}


@pytest.mark.parametrize(
    ("negatives", "kind"), [("none", Dataset), ("triplet", Dataset), ("margin", dict)]
)
def test_training_data_matches_the_mode(tmp_path, negatives, kind):
    data = training_data(
        write_negative_dataset(tmp_path),
        Recipe(lr=0.05, epochs=1, negatives=negatives),
    )
    assert isinstance(data, kind)
    if negatives == "margin":
        assert set(data) == {"pairs", "negatives"}


def test_fine_tune_refuses_data_of_another_mode(tiny_model, tmp_path):
    model = load_model(tiny_model)
    pairs = Dataset.from_list([{"anchor": "lamp", "positive": "dim lamp"}])
    with pytest.raises(ValueError, match="margin"):
        fine_tune(
            tiny_model / "tokenizer.json",
            model.table,
            pairs,
            Recipe(lr=0.05, epochs=1, negatives="margin"),
            tmp_path,
        )


def test_margin_loss_pushes_negatives_away(tiny_model, tmp_path):
    model = load_model(tiny_model)
    positives = ["lamp dim", "dim lamp", "lamp"]
    negatives = ["b e", "p m"]
    data = {
        "pairs": Dataset.from_list(
            [
                {"anchor": a, "positive": b}
                for a in positives
                for b in positives
                if a != b
            ]
        ),
        "negatives": Dataset.from_list(
            [
                {"sentence1": n, "sentence2": p, "label": 0.0}
                for n in negatives
                for p in positives
            ]
        ),
    }
    recipe = Recipe(lr=0.1, epochs=5, negatives="margin")

    def similarity(table):
        table_model = StaticTable(model.tokenizer, table, model.unk_id)
        return float(
            (embed(table_model, negatives) @ embed(table_model, positives).T).mean()
        )

    trained = fine_tune(
        tiny_model / "tokenizer.json", model.table, data, recipe, tmp_path
    )
    assert similarity(trained) < similarity(model.table)


# "snow☃" alone has no known token, so it embeds to zero and the tiny model gets no
# gradient from it. "b" gives the negative a real vector.
NEGATIVE = "snow☃ b"


@pytest.mark.parametrize("negatives", ["none", "triplet", "margin"])
def test_fine_tune_changes_rows_and_is_seeded(tiny_model, tmp_path, negatives):
    model = load_model(tiny_model)
    words = ["a", "b", "e", "l", "m", "p", "lamp", "dim"]
    pairs = [
        {"anchor": f"{x} {y}", "positive": f"{y} {x} snow☃ lamps"}
        for x in words
        for y in words
    ]
    data = {
        "none": Dataset.from_list(pairs),
        "triplet": Dataset.from_list([p | {"negative": NEGATIVE} for p in pairs]),
        "margin": {
            "pairs": Dataset.from_list(pairs),
            "negatives": Dataset.from_list(
                [
                    {"sentence1": NEGATIVE, "sentence2": p["anchor"], "label": 0.0}
                    for p in pairs
                ]
            ),
        },
    }[negatives]
    recipe = Recipe(lr=0.05, epochs=1, negatives=negatives)

    first = fine_tune(
        tiny_model / "tokenizer.json", model.table, data, recipe, tmp_path / "one"
    )
    second = fine_tune(
        tiny_model / "tokenizer.json", model.table, data, recipe, tmp_path / "two"
    )

    assert first.dtype == np.float32 and first.shape == model.table.shape
    assert not np.allclose(first, model.table)
    np.testing.assert_array_equal(first[model.unk_id], model.table[model.unk_id])
    np.testing.assert_array_equal(first, second)
