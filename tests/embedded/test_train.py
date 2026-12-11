import json

import numpy as np
from datasets import Dataset

from usem_embedded.embed import load_model
from usem_embedded.train import Recipe, fine_tune, training_pairs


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


def test_fine_tune_changes_rows_and_is_seeded(tiny_model, tmp_path):
    model = load_model(tiny_model)
    words = ["a", "b", "e", "l", "m", "p", "lamp", "dim"]
    pairs = Dataset.from_list(
        [
            {"anchor": f"{x} {y}", "positive": f"{y} {x} snow☃ lamps"}
            for x in words
            for y in words
        ]
    )
    recipe = Recipe(lr=0.05, epochs=1)

    first = fine_tune(
        tiny_model / "tokenizer.json", model.table, pairs, recipe, tmp_path / "one"
    )
    second = fine_tune(
        tiny_model / "tokenizer.json", model.table, pairs, recipe, tmp_path / "two"
    )

    assert first.dtype == np.float32 and first.shape == model.table.shape
    assert not np.allclose(first, model.table)
    np.testing.assert_array_equal(first[model.unk_id], model.table[model.unk_id])
    np.testing.assert_array_equal(first, second)
