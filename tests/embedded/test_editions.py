import json

import numpy as np
import pytest
from tokenizers import processors

from conftest import passage, query, tiny_tokenizer, write_dataset, write_jsonl
from usem_embedded import editions
from usem_embedded.editions import ALIGN_EPOCHS, misses, on_cases_of
from usem_embedded.embed import ModelError, load_model, sha256_file
from usem_embedded.export import BASELINE_TEXTS, FIXTURE_TEXTS
from usem_embedded.quantize import decode, encode
from usem_embedded.sizes import ALIGNMENT_TEXTS
from usem_embedded.split import read_records
from usem_embedded.train import Recipe


def scores(routing: float, wrong: int, hit: float) -> dict:
    return {"routing_accuracy": routing, "wrong_actions": wrong, "hit_at_3": hit}


@pytest.mark.parametrize(
    ("candidate", "size", "found"),
    [
        (scores(0.18, 10, 0.60), "500k", []),
        (scores(0.18, 17, 0.60), "500k", ["reference:wrong_actions"]),
        (
            scores(0.14, 10, 0.60),
            "500k",
            ["reference:routing_accuracy", "english:routing_accuracy"],
        ),
        (scores(0.18, 10, 0.57), "500k", ["english:hit_at_3"]),
        (scores(0.18, 10, 0.58), "1m", []),
    ],
)
def test_the_release_rule(candidate, size, found):
    reference, english = scores(0.16, 16, 0.50), scores(0.20, 11, 0.63)
    assert misses(candidate, reference, english, size) == found


@pytest.mark.parametrize(
    ("size", "found"), [("500k", []), ("1m", ["reference:hit_at_3"])]
)
def test_two_and_a_half_points_of_loss_only_passes_at_500k(size, found):
    control = scores(0.20, 10, 0.70)
    assert misses(scores(0.20, 10, 0.675), control, control, size) == found


def outcomes(commands: dict, negatives: dict, queries: dict) -> dict:
    return {
        "outcomes": {
            "routing_accuracy": commands,
            "wrong_actions": negatives,
            "hit_at_3": queries,
            "general_hit_at_3": {"g": True},
        }
    }


def test_english_is_scored_on_the_cases_of_the_edition():
    english = outcomes({"a": True, "b": False}, {"n": False, "m": False}, {"q": True})
    edition = outcomes({"a": False}, {"n": True}, {"q": True})

    result = on_cases_of(english, edition)

    assert (result["routing_accuracy"], result["wrong_actions"]) == (1.0, 1)
    with pytest.raises(ValueError, match="b"):
        on_cases_of(edition, english)


def test_alignment_grid_stops_before_the_rows_overfit_the_translations() -> None:
    assert ALIGN_EPOCHS == (20, 30, 45, 60)


@pytest.fixture
def corpora(tmp_path, monkeypatch):
    for code in ("en", "it"):
        folder = write_dataset(tmp_path / code)
        commands = folder / "data/commands.jsonl"
        commands.write_text(commands.read_text().replace("set uart2 low", "dim lamp"))
        if code == "it":
            records = read_records(commands)
            records[0]["family"] = "lamp"
            write_jsonl(commands, records)
            passages = folder / "data/passages.jsonl"
            queries = folder / "data/queries.jsonl"
            write_jsonl(
                passages,
                read_records(passages)
                + [
                    passage("p-lamp", "lamp.rst", "lamp", "train"),
                    passage("p-dim", "dim.rst", "dim", "train"),
                ],
            )
            write_jsonl(
                queries,
                read_records(queries)
                + [
                    query("q-lamp", "a lamp", ["p-lamp"], "train"),
                    query("q-dim", "dim lamp", ["p-dim"], "train"),
                ],
            )
        (folder / "sources.lock.json").write_text("{}")
        manifest = {
            "files": {
                f"data/{p.name}": sha256_file(p)
                for p in (folder / "data").glob("*.jsonl")
            },
            "sources_lock_sha256": sha256_file(folder / "sources.lock.json"),
        }
        if code == "it":
            manifest["language"] = code
            baseline = folder / "baseline.json"
            baseline.write_text('["accendi la lampada", "spegni la lampada"]')
            monkeypatch.setitem(
                editions.EDITION_BASELINE_SHA256, code, sha256_file(baseline)
            )
        path = folder / "manifest.json"
        path.write_text(json.dumps(manifest))
        monkeypatch.setitem(editions.EDITION_MANIFEST_SHA256, code, sha256_file(path))
    return tmp_path / "en", tmp_path / "it"


@pytest.mark.parametrize(
    "change", ["language", "data/commands.jsonl", "manifest.json", "baseline.json"]
)
def test_train_and_score_reject_mismatched_corpora(corpora, tmp_path, change):
    english, dataset = corpora
    language = "fr" if change == "language" else "it"
    if change != "language":
        path = dataset / change
        path.write_bytes(path.read_bytes() + b" ")
    args = (language, english, dataset, tmp_path, tmp_path / "lab")
    error = "not the fr dataset" if change == "language" else "checksum mismatch"
    with pytest.raises(ModelError, match=error):
        editions.train_language(*args)
    with pytest.raises(ModelError, match=error):
        editions.score_language(*args, "test")
    assert not (tmp_path / "lab").exists()


@pytest.mark.parametrize("size", ["500k", "1m"])
def test_english_control_rejects_another_model_with_valid_sums(
    size, tiny_model, tmp_path, monkeypatch
):
    folder = tmp_path / editions.FOLDERS[size]
    folder.symlink_to(tiny_model, target_is_directory=True)
    files = ("model.safetensors", "tokenizer.json")
    sums = {name: sha256_file(folder / name) for name in files}
    (folder / "SHA256SUMS").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sums.items())
    )
    other_size = "500k" if size == "1m" else "1m"
    other = editions.RELEASES[editions.FOLDERS[other_size]]
    monkeypatch.setitem(other.lab.sha256, other.lab_folder, sums)
    release = editions.RELEASES[folder.name]
    with pytest.raises(ModelError, match="checksum mismatch for .*model.safetensors"):
        editions._english_model(tmp_path, size)
    expected = release.lab.sha256[release.lab_folder]
    monkeypatch.setitem(expected, "model.safetensors", sums["model.safetensors"])
    with pytest.raises(ModelError, match="checksum mismatch for .*tokenizer.json"):
        editions._english_model(tmp_path, size)
    monkeypatch.setitem(expected, "tokenizer.json", sums["tokenizer.json"])
    editions._english_model(tmp_path, size)


def test_train_and_score_both_sizes(
    corpora, tiny_model, tmp_path, monkeypatch, run_cli
):
    pieces = tmp_path / editions.FOLDERS["pieces"]
    pieces.mkdir()
    path = pieces / "tokenizer.json"
    tokenizer = tiny_tokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(single="$A")
    tokenizer.save(str(path))
    monkeypatch.setattr(editions, "PIECES_TOKENIZER_SHA256", sha256_file(path))
    monkeypatch.setattr(
        editions, "_reference", lambda models, dim: load_model(tiny_model)
    )
    monkeypatch.setattr(
        editions, "_english_model", lambda models, size: load_model(tiny_model)
    )
    monkeypatch.setattr(editions, "ALIGN_EPOCHS", (1, 2))
    contrastive = Recipe(lr=0.01, epochs=1)
    monkeypatch.setattr(editions, "CONTRASTIVE", (None, contrastive))
    align, tune, measure = editions.align_rows, editions.fine_tune, editions.measure
    aligned = []
    tuned = []

    def track_alignment(*args):
        aligned.append(align(*args))
        return aligned[-1]

    def track_training(path, rows, data, recipe, out):
        np.testing.assert_array_equal(rows, aligned[-1])
        assert recipe == contrastive
        assert data.to_list() == [
            {"anchor": "a lamp", "positive": "lamp"},
            {"anchor": "dim lamp", "positive": "dim"},
        ]
        trained = tune(path, rows, data, recipe, out)
        tuned.append(decode(encode(trained, "int8-row")))
        return trained

    def prefer_first_tuned_table(model, cases):
        result = measure(model, cases)
        if any(np.array_equal(model.table, rows) for rows in tuned[::2]):
            result.update(scores(1.0, 0, 1.0))
        return result

    monkeypatch.setattr(editions, "align_rows", track_alignment)
    monkeypatch.setattr(editions, "fine_tune", track_training)
    monkeypatch.setattr(editions, "measure", prefer_first_tuned_table)
    build = editions.build_vocab

    def tiny_vocab(pieces, train, vocabulary, reports, **kwargs):
        return build(
            pieces, train, {8000: 19, 16000: 20}[vocabulary], reports, **kwargs
        )

    monkeypatch.setattr(editions, "build_vocab", tiny_vocab)
    lab = tmp_path / "lab"
    args = {
        "language": "it",
        "english": corpora[0],
        "dataset": corpora[1],
        "models": tmp_path,
    }
    run_cli("edition-train", **args, out=lab, dataset_revision="revision")
    assert len(aligned) == len(tuned) == 4
    monkeypatch.setattr(editions, "measure", measure)
    output = tmp_path / "test.json"
    run_cli("edition-score", **args, lab=lab, split="test", out=output)
    recorded = json.loads(output.read_text())
    assert recorded["language"] == "it"
    assert recorded["split"] == "test"
    assert set(recorded["sizes"]) == {"500k", "1m"}
    baseline = json.loads((corpora[1] / "baseline.json").read_text())
    edge_cases = FIXTURE_TEXTS[len(BASELINE_TEXTS) :]
    runs = [json.loads(line) for line in (lab / "runs.jsonl").read_text().splitlines()]
    for size, expected in zip(("500k", "1m"), tuned[::2], strict=True):
        folder = lab / editions.folder_name("it", size)
        reference = json.loads((folder / "reference.json").read_text())
        assert [entry["text"] for entry in reference["texts"]] == [
            *baseline,
            *edge_cases,
            *ALIGNMENT_TEXTS,
        ]
        recipe = json.loads((folder / "recipe.json").read_text())
        assert recipe["chosen"]["run"] == "align1-c1"
        np.testing.assert_array_equal(load_model(folder).table, expected)
        assert recipe["sources"]["dataset"]["revision"] == "revision"
        assert recipe["chosen"] == editions.best_run(
            [run for run in runs if run["size"] == size]
        )
        assert recorded["sizes"][size]["candidate"]["cases"]["commands"] == 3


@pytest.mark.parametrize(
    ("stronger", "expected"), [(64, ["reference:routing_accuracy"]), (256, [])]
)
def test_only_the_64_value_reference_gates_qualification(
    corpora, tmp_path, monkeypatch, stronger, expected
):
    def measure(model, cases):
        commands = {"a": True, "b": model == stronger}
        return outcomes(commands, {"n": True}, {"q": True}) | scores(
            sum(commands.values()) / 2, 0, 1.0
        )

    monkeypatch.setattr(editions, "_reference", lambda models, dim: dim)
    monkeypatch.setattr(editions, "_english_model", lambda models, size: "en")
    monkeypatch.setattr(editions, "load_model", lambda path: "candidate")
    monkeypatch.setattr(editions, "measure", measure)
    result = editions.score_language("it", *corpora, tmp_path, tmp_path, "test")
    for size in ("500k", "1m"):
        entry = result["sizes"][size]
        assert entry["misses"] == expected
        for dim in (64, 256):
            better = dim == stronger
            assert entry[f"reference_d{dim}"]["routing_accuracy"] == (
                1.0 if better else 0.5
            )
            comparison = entry[f"against_reference_d{dim}"]
            assert comparison["deltas"]["routing_accuracy"]["points"] == (
                -50 if better else 0
            )
            assert comparison["shortfalls"] == (["routing_accuracy"] if better else [])
