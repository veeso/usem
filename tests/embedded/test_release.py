import json
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import TINY_VOCAB
from usem_embedded import release
from usem_embedded.embed import ModelError, load_model, sha256_file
from usem_embedded.export import export_model
from usem_embedded.image import V1Header, write_image
from usem_embedded.quantize import decode, encode
from usem_embedded.release import (
    MODEL_FILES,
    Release,
    build_release,
    check_release,
    evidence,
    official_name,
)


@pytest.mark.parametrize(
    ("repository", "name"),
    [
        ("usem-500k-en", "µSEM-500K-en"),
        ("usem-1m-en", "µSEM-1M-en"),
        ("usem-1m-multilingual", "µSEM-1M-multilingual"),
    ],
)
def test_official_name(repository, name):
    assert official_name(repository) == name


@pytest.mark.parametrize(
    "repository",
    ["usem-500K-en", "usem-250k-en", "usem-500k", "usem-500k-pt", "usem-lab-en-splits"],
)
def test_official_name_refuses_other_names(repository):
    with pytest.raises(ValueError, match=repository):
        official_name(repository)


FOLDER = "tiny-int8-row"


@pytest.fixture
def lab(tiny_model, tmp_path, monkeypatch) -> Path:
    """A one-model Lab, pinned as the source of `usem-500k-en`."""
    encoded = encode(load_model(tiny_model).table, "int8-row")
    folder = tmp_path / "lab" / FOLDER
    export_model(
        tiny_model / "tokenizer.json", decode(encoded), {"shape": "tiny"}, folder
    )
    header = V1Header(len(TINY_VOCAB), 4, 1, 100, b"vocab")
    (folder / "packed.bin").write_bytes(write_image(header, encoded, version=3))
    pin(folder, monkeypatch)
    monkeypatch.setitem(
        release.RELEASES, "usem-500k-en", Release(FOLDER, "control", 0.03, 1_000_000)
    )
    return tmp_path / "lab"


def pin(folder: Path, monkeypatch) -> None:
    sums = {name: sha256_file(folder / name) for name in MODEL_FILES}
    monkeypatch.setitem(release.SHAPES_LAB_SHA256, FOLDER, sums)


def test_build_release_writes_a_folder_that_checks(lab, tmp_path):
    (lab / FOLDER / "plan.json").write_text("{}")
    out = tmp_path / "out"

    manifest = build_release("usem-500k-en", lab, out)

    assert {p.name for p in out.iterdir()} == {
        *MODEL_FILES,
        "manifest.json",
        "SHA256SUMS",
    }
    assert manifest["name"] == "µSEM-500K-en"
    assert (manifest["vocab_size"], manifest["dim"]) == (len(TINY_VOCAB), 4)
    assert manifest["parameters"] == len(TINY_VOCAB) * 4
    assert manifest["encoding"] == "int8-row"
    assert check_release(out) <= 1e-5


def test_build_release_refuses_a_changed_lab_file(lab, tmp_path):
    (lab / FOLDER / "recipe.json").write_text("{}")
    with pytest.raises(ModelError, match="recipe.json"):
        build_release("usem-500k-en", lab, tmp_path / "out")


def test_build_release_refuses_an_image_over_the_ceiling(lab, tmp_path, monkeypatch):
    size = (lab / FOLDER / "packed.bin").stat().st_size
    small = replace(release.RELEASES["usem-500k-en"], max_packed_bytes=size - 1)
    monkeypatch.setitem(release.RELEASES, "usem-500k-en", small)
    with pytest.raises(ModelError, match=str(size)):
        build_release("usem-500k-en", lab, tmp_path / "out")


@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_check_release_names_the_damaged_file(lab, tmp_path, damage):
    out = tmp_path / "out"
    build_release("usem-500k-en", lab, out)
    if damage == "changed":
        (out / "packed.bin").write_text("version https://git-lfs.github.com/spec/v1\n")
    else:
        (out / "packed.bin").unlink()
    with pytest.raises(ModelError, match="packed.bin"):
        check_release(out)


def test_check_release_refuses_vectors_of_another_model(lab, tmp_path, monkeypatch):
    path = lab / FOLDER / "reference.json"
    data = json.loads(path.read_text())
    data["texts"][0]["vector"][0] += 0.01
    path.write_text(json.dumps(data))
    pin(lab / FOLDER, monkeypatch)
    out = tmp_path / "out"
    build_release("usem-500k-en", lab, out)
    with pytest.raises(ModelError, match="reference.json"):
        check_release(out)


def scores(routing: float, wrong: int, hits: dict[str, bool]) -> dict:
    return {
        "routing_accuracy": routing,
        "wrong_actions": wrong,
        "hit_at_3": sum(hits.values()) / len(hits),
        "general_hit_at_3": 1.0,
        "outcomes": {
            "routing_accuracy": {"c": True},
            "wrong_actions": {"n": True},
            "hit_at_3": hits,
            "general_hit_at_3": {"g": True},
        },
    }


def evidence_inputs(hits: dict[str, bool]) -> tuple[dict, dict]:
    potion = {"c0-potion-base-2M": scores(0.50, 3, {"q": True})}
    shapes = {
        "split": "test",
        "results": {
            "reference": scores(0.50, 1, hits),
            FOLDER: scores(0.46, 2, hits),
            "control": scores(0.10, 9, hits),
        },
    }
    return potion, shapes


def test_evidence_judges_against_potion_and_the_reference(lab):
    result = evidence("usem-500k-en", *evidence_inputs({"q": True}))

    assert result["split"] == "test"
    assert result["against_potion"]["shortfalls"] == ["routing_accuracy"]
    assert result["against_reference"]["shortfalls"] == [
        "routing_accuracy",
        "wrong_actions",
    ]
    assert result["size_matched_control"]["folder"] == "control"


def test_evidence_refuses_scores_of_other_cases(lab):
    with pytest.raises(ValueError, match="cases"):
        evidence("usem-500k-en", *evidence_inputs({"other": True}))


@pytest.mark.parametrize("damage", ["missing", "other shape"])
def test_check_release_names_a_missing_or_wrong_manifest(lab, tmp_path, damage):
    out = tmp_path / "out"
    build_release("usem-500k-en", lab, out)
    if damage == "missing":
        (out / "manifest.json").unlink()
    else:
        manifest = json.loads((out / "manifest.json").read_text())
        manifest["vocab_size"] += 1
        (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ModelError, match="manifest.json"):
        check_release(out)
