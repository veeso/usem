import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from conftest import (
    TINY_VOCAB,
    passage,
    query,
    tiny_tokenizer,
    write_dataset,
    write_jsonl,
)
from usem_embedded import multilingual, multilingual_data
from usem_embedded.embed import ModelError, StaticTable, load_model
from usem_embedded.export import BASELINE_TEXTS, FIXTURE_TEXTS
from usem_embedded.sizes import ALIGNMENT_TEXTS
from usem_embedded.split import read_records
from usem_embedded.train import Recipe
from usem_embedded.vocab import SPECIALS


def edition(rows: dict[str, float]) -> StaticTable:
    """One value per word, after the special tokens."""
    tokens = [*SPECIALS, *rows]
    vocab = {token: index for index, token in enumerate(tokens)}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    table = np.array([[0.0]] * len(SPECIALS) + [[v] for v in rows.values()])
    return StaticTable(tokenizer, table.astype(np.float32), 1)


def test_the_vocabulary_is_the_union_with_the_special_tokens_first():
    editions = {
        "en": edition({"lamp": 0, "dim": 0}),
        "it": edition({"luce": 0, "lamp": 0}),
    }
    assert multilingual.combined_tokens(editions) == (*SPECIALS, "dim", "lamp", "luce")


def test_counts_ignore_unknown_words():
    model = edition({"lamp": 0, "dim": 0})
    assert multilingual.token_counts(model, ["dim lamp", "Lamp x"]) == {
        "lamp": 2,
        "dim": 1,
    }


def test_a_row_is_the_mean_of_its_editions_weighted_by_use():
    editions = {
        "en": edition({"both": 0, "only-en-uses": 5, "unused": 2}),
        "it": edition({"both": 4, "only-en-uses": 9, "unused": 4, "luce": 7}),
    }
    counts = {"en": Counter({"both": 3, "only-en-uses": 1}), "it": Counter({"both": 1})}
    tokens = ("both", "only-en-uses", "unused", "luce")
    rows = multilingual.combined_rows(tokens, editions, counts)
    assert rows.dtype == np.float32
    assert rows[:, 0].tolist() == [1.0, 5.0, 3.0, 7.0]


def passages(*texts: str) -> list[dict]:
    return [{"id": f"p{n}", "text": text} for n, text in enumerate(texts, 1)]


def test_cross_language_names_the_query_language_first_and_skips_lost_passages(
    monkeypatch,
):
    model = StaticTable(tiny_tokenizer(), np.eye(len(TINY_VOCAB), dtype=np.float32), 1)
    embed = multilingual.embed
    batches = Counter()

    def record_batch(model, texts):
        batches[tuple(texts)] += 1
        return embed(model, texts)

    monkeypatch.setattr(multilingual, "embed", record_batch)
    cases = {
        # "m" is orthogonal to every Italian passage, so its target, the last, is missed.
        "en": SimpleNamespace(
            queries=[{"id": "q1", "text": "m", "passage_ids": ["p4"]}],
            passages=passages("lamp", "a", "b", "e"),
        ),
        "it": SimpleNamespace(
            queries=[
                {"id": "q1", "text": "lamp", "passage_ids": ["p1"]},
                {"id": "q2", "text": "a", "passage_ids": ["lost"]},
            ],
            passages=passages("lamp", "a", "b", "dim"),
        ),
        "fr": SimpleNamespace(
            queries=[{"id": "q1", "text": "b", "passage_ids": ["p3"]}],
            passages=passages("e", "a", "b", "dim"),
        ),
    }
    found = multilingual.cross_language(model, cases)
    assert {name: score.outcomes for name, score in found.items()} == {
        "en>it": {"q1": False},
        "en>fr": {"q1": False},
        "it>en": {"q1": True},
        "it>fr": {"q1": True},
        "fr>en": {"q1": True},
        "fr>it": {"q1": True},
    }
    assert batches == Counter(
        tuple(record["text"] for record in records)
        for subset in cases.values()
        for records in (subset.passages, subset.queries)
    )


def scores(routing: float, wrong: int, hit: float) -> dict:
    return {"routing_accuracy": routing, "wrong_actions": wrong, "hit_at_3": hit}


@pytest.mark.parametrize(
    ("size", "cross_miss"), [("500k", []), ("1m", ["it>en:reference:hit_at_3"])]
)
def test_misses_name_the_language_and_the_direction(size, cross_miss):
    fine = {
        "candidate": scores(0.18, 10, 0.60),
        "reference_d64": scores(0.16, 16, 0.50),
        "dedicated": scores(0.20, 11, 0.63),
    }
    worse = fine | {"candidate": scores(0.18, 17, 0.57)}
    cross = {"en>it": (0.40, 0.20), "it>en": (0.375, 0.40)}
    assert multilingual.shared_misses({"en": fine, "it": worse}, cross, size) == [
        "it:reference:wrong_actions",
        "it:dedicated:hit_at_3",
        *cross_miss,
    ]


def test_the_run_with_fewest_misses_wins_then_the_best_mean():
    def run(name, missed, cross):
        return {
            "run": name,
            "shortfalls": missed,
            "cross_hit_at_3": cross,
            "routing_accuracy": 0.2,
            "hit_at_3": 0.5,
        }

    runs = [run("a", ["x", "y"], 0.9), run("b", ["x"], 0.4), run("c", ["x"], 0.5)]
    assert multilingual.choose_run(runs)["run"] == "c"
    assert multilingual.choose_run([*runs, run("d", ["z"], 0.5)])["run"] == "c"


ENGLISH_BASELINE = ["turn on the lamp", "turn off the lamp"]
ITALIAN_BASELINE = ["accendi la lampada", "spegni la lampada"]


def write_language(folder, baseline, passage_id, text, target):
    """A tiny dataset whose one training command, passage and query are its own."""
    write_dataset(folder)
    commands = folder / "data/commands.jsonl"
    records = [r | {"family": r["id"]} for r in read_records(commands)]
    records[0]["text"] = "dim lamp"
    write_jsonl(commands, records)
    for name, extra in (
        ("passages", passage(passage_id, "doc.rst", target, "train")),
        ("queries", query(f"q-{passage_id}", text, [passage_id], "train")),
    ):
        path = folder / "data" / f"{name}.jsonl"
        write_jsonl(path, [*read_records(path), extra])
    (folder / "baseline.json").write_text(json.dumps(baseline))


@pytest.fixture
def corpus(tmp_path, monkeypatch, tiny_model):
    root = tmp_path / "corpus"
    write_language(root / "en", ENGLISH_BASELINE, "p-lamp", "a lamp", "lamp")
    write_language(root / "it", ITALIAN_BASELINE, "p-dim", "dim lamp", "dim")
    (root / "manifest.json").write_text("{}")
    tokenizer = tiny_tokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(single="$A")
    tokenizer.save(str(tiny_model / "tokenizer.json"))
    for module in (multilingual, multilingual_data):
        monkeypatch.setattr(module, "LANGUAGES", ("en", "it"))
    monkeypatch.setattr(multilingual, "check_multilingual", lambda dataset: None)
    monkeypatch.setattr(multilingual, "ALIGN_EPOCHS", (1, 2))
    monkeypatch.setattr(multilingual, "CONTRASTIVE", (None, Recipe(lr=0.01, epochs=1)))
    monkeypatch.setattr(
        multilingual, "load_multilingual", lambda folder, dim: load_model(tiny_model)
    )
    monkeypatch.setattr(
        multilingual, "dedicated_folder", lambda releases, size, language: tiny_model
    )
    monkeypatch.setattr(
        multilingual,
        "dedicated_model",
        lambda releases, size, language: load_model(tiny_model),
    )
    return root


def test_train_and_score_both_sizes(corpus, tmp_path, run_cli, monkeypatch):
    lab = tmp_path / "lab"
    options = {"dataset": corpus, "releases": tmp_path, "reference": tmp_path}
    run_cli("multilingual-train", **options, out=lab, dataset_revision="revision")
    load_reference = multilingual.load_multilingual
    reference_loads = []

    def record_reference_load(folder, dim):
        reference_loads.append((folder, dim))
        return load_reference(folder, dim)

    monkeypatch.setattr(multilingual, "load_multilingual", record_reference_load)
    output = tmp_path / "test.json"
    run_cli("multilingual-score", **options, lab=lab, split="test", out=output)

    assert reference_loads == [(tmp_path, multilingual.WIDE)]
    runs = [json.loads(line) for line in (lab / "runs.jsonl").read_text().splitlines()]
    recorded = json.loads(output.read_text())
    for size in ("500k", "1m"):
        folder = lab / multilingual.folder_name(size)
        sized = [run for run in runs if run["size"] == size]
        assert [run["run"] for run in sized] == [
            "align1-none",
            "align1-c1",
            "align2-none",
            "align2-c1",
        ]
        recipe = json.loads((folder / "recipe.json").read_text())
        assert recipe["chosen"] == multilingual.choose_run(sized)
        assert recipe["vocabulary"]["entries"] == len(TINY_VOCAB)
        assert recipe["sources"]["dataset"]["revision"] == "revision"
        reference = json.loads((folder / "reference.json").read_text())["texts"]
        assert [entry["text"] for entry in reference] == [
            *ENGLISH_BASELINE,
            *ITALIAN_BASELINE,
            *FIXTURE_TEXTS[len(BASELINE_TEXTS) :],
            *ALIGNMENT_TEXTS,
        ]
        entry = recorded["sizes"][size]
        assert set(entry["languages"]) == {"en", "it"}
        assert set(entry["cross_language"]) == {"en>it", "it>en"}
        direction = entry["cross_language"]["it>en"]
        assert (direction["query_language"], direction["passage_language"]) == (
            "it",
            "en",
        )
        assert direction["cases"] == 2
        assert isinstance(entry["misses"], list)
    assert recorded["language"] == "multilingual"


def test_a_direction_below_potion_is_a_recorded_miss(
    corpus, tmp_path, run_cli, monkeypatch
):
    lab = tmp_path / "lab"
    options = {"dataset": corpus, "releases": tmp_path, "reference": tmp_path}
    run_cli("multilingual-train", **options, out=lab, dataset_revision="revision")
    calls = []

    def lower_than_the_controls(model, cases):
        calls.append(model)
        rate = 0.9 if len(calls) <= 2 else 0.1
        return {
            direction: SimpleNamespace(hit_rate=rate, outcomes={"q": True})
            for direction in ("en>it", "it>en")
        }

    monkeypatch.setattr(multilingual, "cross_language", lower_than_the_controls)
    scores = multilingual.score_multilingual(corpus, tmp_path, tmp_path, lab, "test")
    for size in ("500k", "1m"):
        assert {"en>it:reference:hit_at_3", "it>en:reference:hit_at_3"} <= set(
            scores["sizes"][size]["misses"]
        )


def test_a_dedicated_model_must_be_the_pinned_one(tiny_model, tmp_path):
    (tmp_path / "usem-1m-it").symlink_to(tiny_model, target_is_directory=True)
    with pytest.raises(ModelError, match="checksum mismatch"):
        multilingual.dedicated_model(tmp_path, "1m", "it")
