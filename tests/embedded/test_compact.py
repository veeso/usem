import json
from pathlib import Path

import pytest

from usem_embedded.compact import (
    against_reference,
    build_variants,
    check_reference,
    neighbor_recall,
    select,
)
from usem_embedded.embed import ModelError, load_model, sha256_file
from usem_embedded.image import V1Header, write_image
from usem_embedded.quantize import encode

WIDTHS = (4, 2)
VARIANTS = [
    "d2-f16",
    "d2-f32",
    "d2-int8-row",
    "d2-int8-table",
    "d4-f16",
    "d4-int8-row",
    "d4-int8-table",
]


@pytest.fixture
def reference(tiny_model: Path) -> Path:
    """The tiny model with its version 1 image."""
    table = load_model(tiny_model).table
    v1 = V1Header(len(table), 4, 1, 100, b"a small vocabulary")
    (tiny_model / "model.bin").write_bytes(write_image(v1, encode(table, "f32")))
    return tiny_model


def test_build_writes_every_variant(reference, tmp_path):
    out = tmp_path / "lab"

    build_variants(reference, out, widths=WIDTHS)

    assert sorted(path.name for path in out.iterdir() if path.is_dir()) == VARIANTS
    tokenizer = sha256_file(reference / "tokenizer.json")
    for name in VARIANTS:
        assert load_model(out / name).table.shape[1] == int(name[1])
        assert sha256_file(out / name / "tokenizer.json") == tokenizer


def test_build_is_deterministic(reference, tmp_path):
    for name in ("one", "two"):
        build_variants(reference, tmp_path / name, widths=WIDTHS)

    one, two = (tmp_path / name / "manifest.json" for name in ("one", "two"))
    assert one.read_bytes() == two.read_bytes()


def test_manifest_bytes_and_estimate(reference, tmp_path):
    manifest = build_variants(reference, tmp_path / "lab", widths=WIDTHS)

    for name, variant in manifest["variants"].items():
        total = variant["breakdown"]["total"]
        assert total == len((tmp_path / "lab" / name / "packed.bin").read_bytes())
        assert variant["firmware_estimate"] == 4_561_888 - 4_340_136 + total


def test_vector_error_zero_for_f32(reference, tmp_path):
    build_variants(reference, tmp_path / "lab", widths=WIDTHS)

    recipe = json.loads((tmp_path / "lab" / "d2-f32" / "recipe.json").read_text())
    assert recipe["vector_error"]["rmse"] == 0


def test_check_reference_rejects_other_files(reference):
    with pytest.raises(ModelError):
        check_reference(reference)


def test_neighbor_recall_identical_is_one(tiny_model):
    model = load_model(tiny_model)
    texts = ["lamp", "dim", "a b", "dim lamps", "e l m"]

    assert neighbor_recall(model, model, texts, k=2) == 1.0


def measured(hit: float) -> dict:
    names = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")
    return {
        "routing_accuracy": 0.8,
        "wrong_actions": 1,
        "hit_at_3": hit,
        "outcomes": {name: {} for name in names},
    }


@pytest.mark.parametrize(
    ("width", "missed"), [(64, ["hit_at_3"]), (32, ["hit_at_3"]), (16, [])]
)
def test_each_width_has_its_own_loss_limit(width, missed):
    against = against_reference(measured(0.76), measured(0.795), width)

    assert against["shortfalls"] == missed


def test_selection_picks_smallest_passing():
    def result(width: int, *missed: str) -> dict:
        return {"width": width, "against_reference": {"shortfalls": list(missed)}}

    results = {
        "d64-f32": {"width": 64},
        "d32-f16": result(32),
        "d32-int8-row": result(32),
        "d32-int8-table": result(32, "hit_at_3"),
        "d16-f16": result(16, "wrong_actions"),
    }
    sizes = {
        "d32-f16": 300,
        "d32-int8-row": 200,
        "d32-int8-table": 100,
        "d16-f16": 90,
    }

    assert select(results, sizes) == {32: "d32-int8-row", 16: None}
