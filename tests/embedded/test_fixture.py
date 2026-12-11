import json

import numpy as np

from usem_embedded.embed import encode_ids, load_model
from usem_embedded.export import FIXTURE_TEXTS, export_model, write_reference


def test_reference_round_trips(tiny_model, tmp_path):
    model = load_model(tiny_model)

    write_reference(model, tmp_path / "reference.json")

    texts = json.loads((tmp_path / "reference.json").read_text())["texts"]
    assert [entry["text"] for entry in texts] == list(FIXTURE_TEXTS)
    for entry in texts:
        assert entry["ids_with_unk"] == encode_ids(model, entry["text"], keep_unk=True)
        norm = np.linalg.norm(entry["vector"])
        assert norm == 0 or abs(norm - 1) < 1e-6


def test_export_is_deterministic(tiny_model, tmp_path):
    model = load_model(tiny_model)
    tokenizer = tiny_model / "tokenizer.json"

    first = export_model(tokenizer, model.table, {"lr": 0.01}, tmp_path / "one")
    second = export_model(tokenizer, model.table, {"lr": 0.01}, tmp_path / "two")

    assert first == second
    assert sorted(first) == [
        "config.json",
        "model.safetensors",
        "recipe.json",
        "reference.json",
        "tokenizer.json",
    ]
    np.testing.assert_array_equal(load_model(tmp_path / "one").table, model.table)


def test_reference_takes_extra_texts(tiny_model, tmp_path):
    write_reference(load_model(tiny_model), tmp_path / "ref.json", texts=("lamp",))

    texts = json.loads((tmp_path / "ref.json").read_text())["texts"]
    assert [t["text"] for t in texts] == ["lamp"]
