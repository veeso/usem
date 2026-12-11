import json
import os
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from conftest import TINY_VOCAB
from usem_embedded.embed import (
    ModelError,
    embed,
    encode_ids,
    known_token_ratio,
    load_model,
)

# `CORPUS` of esp-agent `examples/common/src/corpus.rs`.
CORPUS = [
    "The pump motor stops when the bearing temperature exceeds 90 degrees Celsius.",
    "Replace the pump bearing when vibration rises above 7 millimeters per second.",
    "The thermostat lowers the heating to 17 degrees at night.",
    "Connect the display data line to GPIO 21 and the clock line to GPIO 22.",
    "Enter the Wi-Fi network name and password in the provisioning menu.",
    "After an emergency stop, the robot arm returns slowly to its home position.",
    "A watchdog reset in the log means the main task stopped responding.",
    "After a crash, the firmware saves a core dump to flash for later analysis.",
]


def token_id(token: str) -> int:
    return TINY_VOCAB.index(token)


def test_encode_drops_unk_and_special_tokens(tiny_model):
    model = load_model(tiny_model)

    assert encode_ids(model, "Lamp ☃") == [token_id("lamp")]
    assert encode_ids(model, "Lamp ☃", keep_unk=True) == [token_id("lamp"), 1]


def test_encode_reads_special_token_text_as_plain_text(tiny_model):
    model = load_model(tiny_model)

    assert encode_ids(model, "[MASK]", keep_unk=True) == [1, 1, 1]


def test_encode_truncates_at_512(tiny_model):
    model = load_model(tiny_model)

    assert len(encode_ids(model, "lamp " * 600)) == 512
    # Rust spends one of the 512 slots on an unknown word before dropping it.
    assert len(encode_ids(model, "☃ " + "lamp " * 600)) == 511


def test_embed_is_mean_then_unit_norm(tiny_model):
    model = load_model(tiny_model)
    mean = (model.table[token_id("lamp")] + model.table[token_id("dim")]) / 2

    vector = embed(model, ["lamp dim"])[0]

    np.testing.assert_allclose(vector, mean / np.linalg.norm(mean), atol=1e-6)


def test_embed_without_ids_is_zero(tiny_model):
    model = load_model(tiny_model)

    np.testing.assert_array_equal(embed(model, ["", "☃"]), np.zeros((2, 4), np.float32))


def test_rejects_checksum_mismatch(tiny_model):
    with pytest.raises(ModelError, match="checksum"):
        load_model(tiny_model, model_sha256="0" * 64)


def test_rejects_row_count_mismatch(tiny_model):
    path = tiny_model / "model.safetensors"
    save_file({"embeddings": load_file(path)["embeddings"][:-1]}, path)

    with pytest.raises(ModelError, match="rows"):
        load_model(tiny_model)


@pytest.mark.parametrize(
    ("field", "value"),
    [("type", "BPE"), ("continuing_subword_prefix", "@@")],
)
def test_rejects_other_tokenizers(tiny_model, field, value):
    path = tiny_model / "tokenizer.json"
    data = json.loads(path.read_text())
    data["model"][field] = value
    path.write_text(json.dumps(data))

    with pytest.raises(ModelError):
        load_model(tiny_model)


def test_matches_model2vec_on_potion():
    folder = os.environ.get("USEM_POTION_DIR")
    if not folder:
        pytest.skip("USEM_POTION_DIR is not set")
    from model2vec import StaticModel

    ours = embed(load_model(Path(folder)), CORPUS)
    theirs = StaticModel.from_pretrained(folder).encode(CORPUS)

    cosines = (ours * theirs).sum(axis=1) / np.linalg.norm(theirs, axis=1)
    assert cosines.min() >= 0.9999


@pytest.mark.parametrize(
    ("text", "ratio"), [("lamp ☃", 0.5), ("lamp dim", 1.0), ("", 0.0)]
)
def test_known_token_ratio_counts_unknown_words(tiny_model, text, ratio):
    assert known_token_ratio(load_model(tiny_model), text) == ratio
