import json

import pytest

from conftest import write_dataset, write_jsonl
from usem_embedded.localize import localize, review_markdown
from usem_embedded.split import read_records
from usem_embedded.translate import paragraph_id, work_items


@pytest.fixture
def inputs(tmp_path):
    """The shared dataset, with `cmd-val` as a MASSIVE record and Italian texts."""
    english = write_dataset(tmp_path / "en")
    path = english / "data" / "commands.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["source"] = "authored"
        if row["id"] == "cmd-val":
            row |= {"id": "massive:7", "source": "massive-en"}
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (english / "sources.lock.json").write_text('{"sources": []}')
    (english / "manifest.json").write_text('{"salt": "s", "scoring": {}}')
    massive = tmp_path / "it-IT.jsonl"
    massive.write_text(
        json.dumps({"id": "7", "locale": "it-IT", "utt": "abbassa la lampada"}) + "\n"
    )
    texts = {item.id: f"it {item.id}" for item in work_items(english)}
    return english, massive, texts


def build(inputs, tmp_path, changes=None, *, language="it", **options):
    english, massive, texts = inputs
    lines = [
        json.dumps(
            {
                "id": i,
                "text": t,
                "method": "madlad400-3b-mt",
                "language": language,
                "complete": True,
            }
        )
        for i, t in (texts | (changes or {})).items()
    ]
    path = tmp_path / "it.jsonl"
    path.write_text("\n".join(lines) + "\n")
    out = tmp_path / "out"
    manifest = localize(english, [path], massive, "it", out, **options)
    return manifest, {
        name: {r["id"]: r for r in read_records(out / "data" / f"{name}.jsonl")}
        for name in ("commands", "passages", "queries")
    }


def test_records_keep_their_id_split_and_links(inputs, tmp_path):
    manifest, data = build(inputs, tmp_path)

    assert data["commands"]["massive:7"]["text"] == "abbassa la lampada"
    assert data["commands"]["massive:7"]["translation"] == "human"
    assert data["commands"]["cmd-rover"]["split"] == "test"
    assert data["queries"]["q-twai"]["passage_ids"] == ["p-twai"]
    assert data["passages"]["p-twai"]["text"] == "it p-twai"
    assert manifest["language"] == "it"


@pytest.mark.parametrize("change", ["filename", "wrong", "mixed", "missing"])
def test_massive_locale_must_match_the_language(inputs, tmp_path, change):
    english, massive, texts = inputs
    rows = read_records(massive)
    if change == "filename":
        massive = massive.rename(tmp_path / "de-DE.jsonl")
    elif change == "wrong":
        rows[0]["locale"] = "de-DE"
    elif change == "mixed":
        rows.append({"id": "8", "locale": "de-DE", "utt": "Licht aus"})
    else:
        del rows[0]["locale"]
    massive.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="expected MASSIVE locale it-IT"):
        build((english, massive, texts), tmp_path)
    assert not (tmp_path / "out").exists()


def test_build_rejects_another_machine_language(inputs, tmp_path):
    with pytest.raises(ValueError, match="expected translation language it, got fr"):
        build(inputs, tmp_path, language="fr")
    assert not (tmp_path / "out").exists()


def test_a_missing_translation_is_named(inputs, tmp_path):
    del inputs[2]["p-twai"]
    with pytest.raises(ValueError, match="p-twai"):
        build(inputs, tmp_path)


def test_a_text_shared_with_test_leaves_training(inputs, tmp_path):
    changes = {"cmd-train": "Alza  uart2", "cmd-uart": "alza uart2"}
    changes |= {"p-train": "il bus", "p-twai": "il bus"}

    manifest, data = build(inputs, tmp_path, changes)

    assert "cmd-train" not in data["commands"]
    assert "cmd-uart" in data["commands"]
    assert "p-train" not in data["passages"]
    assert "p-twai" in data["passages"]
    assert manifest["dropped"]["duplicates"] == 2


def test_a_translated_baseline_text_is_dropped(inputs, tmp_path):
    changes = {"baseline:00": "ferma la pompa", "cmd-train": "Ferma la pompa"}
    manifest, data = build(inputs, tmp_path, changes)
    assert "cmd-train" not in data["commands"]
    assert manifest["dropped"]["frozen"] == 1


@pytest.mark.parametrize(
    ("kind", "reviewed"), [(None, False), ("ai", False), ("human", True)]
)
def test_only_a_human_review_marks_test_records(inputs, tmp_path, kind, reviewed):
    review = {"kind": kind, "reviewed_on": "2026-12-13"} if kind else None
    manifest, data = build(inputs, tmp_path, review=review)
    assert manifest["review"] == review
    assert data["commands"]["cmd-rover"]["reviewed"] is reviewed
    assert data["commands"]["cmd-train"]["reviewed"] is False


def test_review_file_lists_only_test_records_in_order(inputs, tmp_path):
    english, _, texts = inputs
    for name in ("general", "general_paragraphs"):
        path = english / "data" / f"{name}.jsonl"
        row = read_records(path)[0] | {
            "split": "validation",
            "paragraph": "validation text",
        }
        if name == "general":
            row |= {"id": "g2", "question": "validation question"}
        path.write_text(json.dumps(row) + "\n" + path.read_text())
    texts.update({"g2": "domanda", paragraph_id("validation text"): "testo"})
    build(inputs, tmp_path, {"cmd-rover": "muovi | avanti"})

    text = review_markdown(inputs[0], tmp_path / "out")

    assert text.index("cmd-rover") < text.index("q-twai") < text.index("p-twai")
    assert "muovi \\| avanti" in text
    assert "cmd-train" not in text
    assert "| g1 | what is a lamp | it g1 |" in text
    pid = paragraph_id("a lamp")
    assert f"| {pid} | a lamp | it {pid} |" in text
    assert "validation" not in text


def test_baseline_removal_preserves_only_retained_targets(inputs, tmp_path):
    path = inputs[0] / "data" / "queries.jsonl"
    rows = read_records(path)
    rows[1]["passage_ids"].append("p-twai")
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    _, data = build(inputs, tmp_path, {"p-twai": inputs[2]["baseline:00"]})

    assert "p-twai" not in data["passages"]
    assert "q-twai" not in data["queries"]
    assert data["queries"]["q-other"]["passage_ids"] == ["p-other"]


def write_corrections(path, texts):
    write_jsonl(
        path,
        [{"id": key, "text": text, "method": "human"} for key, text in texts.items()],
    )


@pytest.mark.parametrize("command", ["language-check", "language-build"])
@pytest.mark.parametrize(
    ("tail", "error"),
    [
        (None, FileNotFoundError),
        (b'{"id":"p-twai","text":"bus', json.JSONDecodeError),
        (b'{"id":"p-twai","text":"\xc3', UnicodeDecodeError),
    ],
)
def test_language_commands_reject_broken_corrections(
    inputs, tmp_path, run_cli, command, tail, error
):
    english, massive, texts = inputs
    base = tmp_path / "base.jsonl"
    write_corrections(base, texts)
    corrections = tmp_path / "corrections.jsonl"
    if tail is not None:
        corrections.write_bytes(tail)
    if command == "language-check":
        work = tmp_path / "work.jsonl"
        run_cli("language-work", dataset=english, out=work)
        options = {"work": work}
    else:
        options = {"dataset": english, "massive": massive}
    out = tmp_path / "out"
    with pytest.raises(error):
        run_cli(
            command, language="it", translations=[base, corrections], out=out, **options
        )
    assert not out.exists()


def test_language_commands(inputs, tmp_path, run_cli, monkeypatch):
    from unittest.mock import Mock

    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    from usem_embedded.pins import TRANSLATOR_REPO, TRANSLATOR_REVISION

    english, massive, texts = inputs
    work = tmp_path / "work.jsonl"
    run_cli("language-work", dataset=english, out=work)
    assert {row["id"] for row in read_records(work)} == set(texts)

    tokenizer = Mock(eos_token_id=1)
    tokenizer.return_value.to.return_value = {"input_ids": torch.tensor([[3], [4]])}
    tokenizer.batch_decode.return_value = [" lampada ", "motore"]
    model = Mock()
    model.to.return_value.eval.return_value.generate.return_value = torch.tensor(
        [[8, 1, 0], [9, 3, 5]]
    )
    load_tokens = Mock(return_value=tokenizer)
    load_model = Mock(return_value=model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokens)
    monkeypatch.setattr(T5ForConditionalGeneration, "from_pretrained", load_model)
    machine = tmp_path / "machine.jsonl"
    items = sorted(
        (row for row in read_records(work) if row["method"] == "machine"),
        key=lambda row: len(row["text"]),
    )[:2]
    write_jsonl(work, items)
    run_cli("language-translate", language="it", work=work, out=machine)
    load_tokens.assert_called_once_with(TRANSLATOR_REPO, revision=TRANSLATOR_REVISION)
    load_model.assert_called_once_with(
        TRANSLATOR_REPO, revision=TRANSLATOR_REVISION, torch_dtype=torch.float16
    )
    assert tokenizer.call_args.args[0] == ["<2it> " + row["text"] for row in items]
    assert [(r["text"], r["complete"]) for r in read_records(machine)] == [
        ("lampada", True),
        ("motore", False),
    ]
    flagged = tmp_path / "flagged.jsonl"
    run_cli(
        "language-check", language="it", work=work, translations=machine, out=flagged
    )
    assert [(r["id"], r["problems"]) for r in read_records(flagged)] == [
        (items[1]["id"], ["incomplete"])
    ]

    corrections = tmp_path / "corrections.jsonl"
    write_corrections(corrections, texts)
    review = tmp_path / "review.json"
    review.write_text('{"kind": "human", "reviewed_on": "2026-12-13"}')
    dataset = tmp_path / "it"
    run_cli(
        "language-build",
        language="it",
        dataset=english,
        massive=massive,
        translations=[machine, corrections],
        review=review,
        out=dataset,
    )
    manifest = json.loads((dataset / "manifest.json").read_text())
    assert manifest["review"] == json.loads(review.read_text())
    report = tmp_path / "review.md"
    run_cli("language-review", english=english, dataset=dataset, out=report)
    assert "| g1 | what is a lamp | it g1 |" in report.read_text()
