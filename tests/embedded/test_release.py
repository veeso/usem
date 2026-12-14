import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import TINY_VOCAB
from usem_embedded import cli, pins, release
from usem_embedded.embed import ModelError, load_model, sha256_file
from usem_embedded.export import export_model
from usem_embedded.image import V1Header, write_image
from usem_embedded.quantize import decode, encode
from usem_embedded.release import (
    MODEL_FILES,
    LabSource,
    Release,
    build_release,
    check_release,
    edition_evidence,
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


@pytest.mark.parametrize("size", ["500k", "1m"])
def test_release_build_packages_the_requested_edition(
    lab, tmp_path, monkeypatch, run_cli, size
):
    source = LabSource(
        repo="veeso/usem-lab-language-editions",
        revision="1" * 40,
        sha256=release.SHAPES_LAB_SHA256,
        dataset=("veeso/usem-corpus-it", "2" * 40),
        parents={"pieces": {"repo": "google-bert/x", "revision": "4" * 40}},
    )
    edition = Release(FOLDER, "", 0.03, 1_000_000, source)
    repository = f"usem-{size}-it"
    monkeypatch.setitem(release.RELEASES, repository, edition)
    (lab / "scores").mkdir()
    expected = {}
    for split, small, large in (("validation", 0.21, 0.31), ("test", 0.22, 0.32)):
        sizes = {
            "500k": {
                "candidate": {"routing_accuracy": small},
                "misses": ["english:hit_at_3"],
            },
            "1m": {
                "candidate": {"routing_accuracy": large},
                "misses": ["reference:wrong_actions"],
            },
        }
        path = lab / "scores" / f"it-{split}.json"
        path.write_text(json.dumps({"language": "it", "split": split, "sizes": sizes}))
        monkeypatch.setitem(cli.EDITION_SCORE_SHA256, path.name, sha256_file(path))
        expected[split] = {"split": split, **sizes[size]}

    out = tmp_path / "out"
    run_cli("release-build", repository=repository, lab=lab, out=out)

    assert json.loads((out / "evaluation.json").read_text()) == expected
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["repository"] == repository
    assert manifest["name"] == f"µSEM-{size.upper()}-it"
    sources = manifest["sources"]
    assert sources["model"]["repo"] == "veeso/usem-lab-language-editions"
    assert sources["split"] == {"repo": "veeso/usem-corpus-it", "revision": "2" * 40}
    assert sources["pieces"]["repo"] == "google-bert/x"
    assert "potion" not in sources


def test_edition_evidence_keeps_the_misses_and_drops_outcomes():
    entry = {
        "candidate": scores(0.2, 1, {"q": True}),
        "reference_d64": scores(0.1, 2, {"q": True}),
        "reference_d256": scores(0.3, 9, {"q": True}),
        "english": scores(0.2, 1, {"q": True}),
        "against_english": {"hit_at_3": 0.0},
        "misses": ["english:hit_at_3"],
    }
    recorded = {"split": "test", "language": "it", "sizes": {"500k": entry}}

    result = edition_evidence("usem-500k-it", recorded)

    assert result["misses"] == ["english:hit_at_3"]
    assert result["split"] == "test"
    assert "outcomes" not in result["candidate"]
    with pytest.raises(ValueError, match="usem-500k-fr"):
        edition_evidence("usem-500k-fr", recorded)


@pytest.mark.parametrize("size", ["500k", "1m"])
def test_release_build_packages_multilingual_evidence(
    lab, tmp_path, monkeypatch, run_cli, size
):
    folder_name = f"multilingual-{size}-d64-int8-row"
    folder = (lab / FOLDER).rename(lab / folder_name)
    sums = {name: sha256_file(folder / name) for name in MODEL_FILES}
    monkeypatch.setitem(release.MULTILINGUAL_LAB_SHA256, folder_name, sums)
    (lab / "scores").mkdir()

    expected = {}
    for split, small, large in (("validation", 0.21, 0.31), ("test", 0.22, 0.32)):
        sizes = {}
        for variant, rate in (("500k", small), ("1m", large)):
            candidate = scores(rate, 1, {"q": True})
            evidence = {
                "cross_language": {
                    "it>en": {
                        "query_language": "it",
                        "passage_language": "en",
                        "candidate": rate,
                        "cases": 1,
                    },
                    "en>it": {
                        "query_language": "en",
                        "passage_language": "it",
                        "candidate": 0.5,
                        "cases": 2,
                    },
                },
                "misses": ["it:dedicated:hit_at_3"],
            }
            sizes[variant] = {
                **evidence,
                "languages": {"it": {"candidate": candidate}},
            }
            if variant == size:
                metrics = {k: v for k, v in candidate.items() if k != "outcomes"}
                expected[split] = {
                    **evidence,
                    "split": split,
                    "languages": {"it": {"candidate": metrics}},
                }
        path = lab / "scores" / f"multilingual-{split}.json"
        path.write_text(
            json.dumps({"language": "multilingual", "split": split, "sizes": sizes})
        )
        monkeypatch.setitem(cli.EDITION_SCORE_SHA256, path.name, sha256_file(path))

    repository = f"usem-{size}-multilingual"
    out = tmp_path / "out"
    run_cli("release-build", repository=repository, lab=lab, out=out)

    assert check_release(out) <= 1e-5
    assert json.loads((out / "evaluation.json").read_text()) == expected
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["repository"] == repository
    assert manifest["name"] == f"µSEM-{size.upper()}-multilingual"
    sources = manifest["sources"]
    assert sources["model"] == {
        "repo": "veeso/usem-lab-multilingual",
        "revision": pins.MULTILINGUAL_LAB_REVISION,
        "folder": folder_name,
    }
    assert sources["split"] == {
        "repo": "veeso/usem-corpus-multilingual",
        "revision": pins.MULTILINGUAL_DATASET[1],
    }
    for repo, revision in (
        *pins.ENGLISH_RELEASES.values(),
        *pins.EDITION_MODELS.values(),
    ):
        _, name = repo.split("/")
        assert sources[name] == {"repo": repo, "revision": revision}


@pytest.mark.parametrize(
    ("repository", "has_scores"), [("usem-500k-it", True), ("usem-500k-en", False)]
)
def test_wrong_potion_flag_leaves_previous_release_intact(
    lab, tmp_path, monkeypatch, repository, has_scores
):
    monkeypatch.setitem(release.RELEASES, repository, release.RELEASES["usem-500k-en"])
    out = tmp_path / "existing"
    out.mkdir()
    (out / "evaluation.json").write_text("{}")
    args = Namespace(
        repository=repository,
        lab=lab,
        out=out,
        potion_scores=lab if has_scores else None,
    )
    with pytest.raises(SystemExit, match="potion-scores"):
        cli.run_release_build(args)
    assert list(out.iterdir()) == [out / "evaluation.json"]
    assert (out / "evaluation.json").read_text() == "{}"


@pytest.mark.parametrize(
    ("change", "error"),
    [("swap", "checksum"), ("edit", "checksum"), ("label", "test scores")],
)
def test_bad_edition_scores_prevent_writes(lab, tmp_path, monkeypatch, change, error):
    scores_dir = lab / "scores"
    scores_dir.mkdir()
    for split in ("validation", "test"):
        path = scores_dir / f"it-{split}.json"
        data = {"language": "it", "sizes": {"500k": {"misses": []}}, "split": split}
        path.write_text(json.dumps(data))
        monkeypatch.setitem(cli.EDITION_SCORE_SHA256, path.name, sha256_file(path))
    test = scores_dir / "it-test.json"
    if change == "edit":
        test.write_text(test.read_text().replace("[]", '["edited"]'))
    else:
        test.write_bytes((scores_dir / "it-validation.json").read_bytes())
        if change == "label":
            monkeypatch.setitem(cli.EDITION_SCORE_SHA256, test.name, sha256_file(test))
    out = tmp_path / "out"
    args = Namespace(repository="usem-500k-it", lab=lab, out=out, potion_scores=None)
    with pytest.raises(ModelError, match=error):
        cli.run_release_build(args)
    assert not out.exists()
