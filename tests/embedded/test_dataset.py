import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from usem_embedded.commands import massive_commands
from usem_embedded.passages import pdf_sections, to_passages
from usem_embedded.sources import Source
from usem_embedded.split import assign_split, build_dataset

RESERVED = ("pump-7b", "conveyor east")
WORDS = [
    "check",
    "the",
    "valve",
    "seal",
    "and",
    "reset",
    "the",
    "motor",
    "drive",
    "before",
    "each",
    "shift",
]


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    # One token per word and per punctuation mark, so token counts are easy to predict.
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    return tokenizer


def source(
    name, kind="git", sector="device-configuration", include=("/docs/**/*.rst",)
):
    return Source(name, sector, kind, "unused", "unused", "Apache-2.0", None, include)


SOURCES = (
    source("manuals"),
    source("massive-en", "url", "smart-home", ("1.1/data/en-US.jsonl",)),
    source(
        "squad-dev", "hf", "general", ("plain_text/validation-00000-of-00001.parquet",)
    ),
)


def sentence(seed: int) -> str:
    words = [WORDS[(seed + i) % len(WORDS)] for i in range(14)]
    return f"Item {seed} says " + " ".join(words) + "."


def massive_line(number, intent, text):
    return json.dumps({"id": str(number), "intent": intent, "utt": text})


@pytest.fixture
def inputs(tmp_path):
    sources = tmp_path / "sources"
    docs = sources / "manuals" / "docs"
    docs.mkdir(parents=True)
    for doc in range(60):
        (docs / f"doc{doc}.rst").write_text(
            f"Manual {doc}\n=========\n\n{sentence(doc * 3)}\n\n"
            f"Wiring\n------\n\n{sentence(doc * 3 + 1)}\n"
        )
    # A training passage equal to a frozen baseline sentence.
    (docs / "frozen.rst").write_text(
        "Frozen\n======\n\nconnect the display data line to GPIO 21 and the clock   line to GPIO 22.\n"
    )
    massive = sources / "massive-en" / "1.1" / "data"
    massive.mkdir(parents=True)
    lines = [
        massive_line(i, "iot_wemo_on", f"switch on plug number {i}") for i in range(40)
    ]
    lines += [
        massive_line(100 + i, "play_music", f"play song number {i}") for i in range(40)
    ]
    lines.append(massive_line(200, "iot_wemo_on", "put the desk lamp on"))
    (massive / "en-US.jsonl").write_text("\n".join(lines) + "\n")
    squad = sources / "squad-dev" / "plain_text"
    squad.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": f"q{i}",
                    "title": f"T{i % 30}",
                    "context": f"c{i}",
                    "question": "why?",
                }
                for i in range(90)
            ]
        ),
        squad / "validation-00000-of-00001.parquet",
    )
    authored = tmp_path / "authored"
    authored.mkdir()
    (authored / "families.yaml").write_text(
        yaml.safe_dump(
            {
                "intents": [
                    {
                        "name": f"{verb}-pump",
                        "sector": "industrial-maintenance",
                        "templates": [
                            f"{verb} {{pump}} variant {n}" for n in range(30)
                        ],
                        "slots": {
                            "pump": ["main pump", "feed pump", "sump pump", "oil pump"]
                        },
                        "reserved": {"pump": list(RESERVED)},
                    }
                    for verb in ("start", "stop")
                ],
                "negatives": [f"order more filters batch {i}" for i in range(10)],
            }
        )
    )
    return sources, authored


def build(inputs, out, tokenizer):
    sources, authored = inputs
    manifest = build_dataset(sources, authored, out, SOURCES, tokenizer)
    data = {
        name: [json.loads(line) for line in (out / "data" / f"{name}.jsonl").open()]
        for name in ("commands", "passages", "queries", "general")
    }
    return manifest, data


def test_no_group_crosses_splits(inputs, tmp_path, tokenizer):
    _, data = build(inputs, tmp_path / "out", tokenizer)

    seen: dict[str, set[str]] = {}
    for record in data["commands"] + data["queries"]:
        seen.setdefault(record["group"], set()).add(record["split"])
    for record in data["passages"]:
        seen.setdefault(record["document"], set()).add(record["split"])
    for record in data["general"]:
        seen.setdefault(record["title"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in seen.values())
    for name in data:
        assert {record["split"] for record in data[name]} >= {"train"}


def test_reserved_names_only_in_test(inputs, tmp_path, tokenizer):
    _, data = build(inputs, tmp_path / "out", tokenizer)

    reserved = [
        r for r in data["commands"] if any(name in r["text"] for name in RESERVED)
    ]
    assert reserved
    assert {record["split"] for record in reserved} == {"test"}


def test_frozen_cases_excluded(inputs, tmp_path, tokenizer):
    manifest, data = build(inputs, tmp_path / "out", tokenizer)

    texts = {
        " ".join(r["text"].lower().split()) for r in data["commands"] + data["passages"]
    }
    assert "put the desk lamp on" not in texts
    assert (
        "connect the display data line to gpio 21 and the clock line to gpio 22."
        not in texts
    )
    assert manifest["excluded_frozen"] == 2


def test_authored_negatives_are_held_out(inputs, tmp_path, tokenizer):
    _, data = build(inputs, tmp_path / "out", tokenizer)

    splits = [
        r["split"]
        for r in data["commands"]
        if r["negative"] and r["source"] == "authored"
    ]
    assert len(splits) == 10
    assert "train" not in splits


def test_drafted_queries_follow_their_passage(inputs, tmp_path, tokenizer):
    _, data = build(inputs, tmp_path / "out", tokenizer)
    passage = next(p for p in data["passages"] if p["split"] == "test")
    (inputs[1] / "queries.jsonl").write_text(
        json.dumps({"text": "what should I look at?", "passage_ids": [passage["id"]]})
        + "\n"
    )

    _, data = build(inputs, tmp_path / "again", tokenizer)

    [query] = [q for q in data["queries"] if q["origin"] == "drafted"]
    assert (query["split"], query["group"], query["sector"]) == (
        "test",
        passage["document"],
        passage["sector"],
    )
    assert not query["reviewed"]
    assert all(
        q["split"] == "train" for q in data["queries"] if q["origin"] == "heading"
    )


def test_passages_fit_128_tokens(tmp_path, tokenizer):
    doc = tmp_path / "long.rst"
    doc.write_text("Title\n=====\n\n" + " ".join(sentence(i) for i in range(40)) + "\n")

    passages = to_passages(doc, source("manuals"), tokenizer, "long.rst")

    assert len(passages) > 1
    assert all(len(tokenizer.encode(p["text"]).ids) <= 128 for p in passages)
    assert all(p["text"].endswith(".") for p in passages)


def test_short_passages_dropped(tmp_path, tokenizer):
    doc = tmp_path / "short.rst"
    doc.write_text("Title\n=====\n\nToo short to keep.\n")

    assert to_passages(doc, source("manuals"), tokenizer, "short.rst") == []


def test_markup_is_removed(tmp_path, tokenizer):
    doc = tmp_path / "markup.rst"
    doc.write_text(
        "Title\n=====\n\n.. code-block:: c\n\n    int hidden = 0;\n\n"
        ".. note::\n\n    Call :cpp:func:`esp_log` on {IDF_TARGET_NAME} with ``tag`` set, see "
        ":ref:`the guide <log-guide>` and `the docs <https://example.org>`_ for details.\n"
    )

    [passage] = to_passages(doc, source("manuals"), tokenizer, "markup.rst")

    assert passage["text"] == (
        "Call esp_log on ESP32 with tag set, see the guide and the docs for details."
    )
    assert passage["section_path"] == ["Title"]


def test_pdf_sections_group_pages_by_module():
    pages = [
        (
            "Valves DOE-HDBK-1018/2-93 TYPES OF VALVES\nA gate valve isolates flow and\n"
            "must be fully open.\nFigure 1 Gate Valve\nRev. 0 ME-04Page 11"
        ),
        (
            "TYPES OF VALVES DOE-HDBK-1018/2-93 Valves\nIt is not for throttling.\n"
            "ME-04 Rev. 0Page 12"
        ),
        "Valves TABLE OF CONTENTS\nTYPES OF VALVES ......... 3\nRev. 0 Page i ME-04",
        "Front matter without a module code",
    ]

    assert pdf_sections(pages) == {
        "ME-04": [
            (
                ["Valves", "Types Of Valves"],
                "A gate valve isolates flow and must be fully open. It is not for throttling.",
            )
        ]
    }


def test_massive_negatives_and_iot_positives(tmp_path):
    path = tmp_path / "en-US.jsonl"
    path.write_text(
        "\n".join(
            [
                massive_line(1, "iot_hue_lightoff", "lights out"),
                massive_line(2, "weather_query", "is it raining"),
                massive_line(3, "qa_stock", "stock prices"),
                massive_line(4, "alarm_set", "wake me at five"),
            ]
        )
        + "\n"
    )

    records = massive_commands(path)

    assert [(r["text"], r["negative"], r["sector"], r["group"]) for r in records] == [
        ("lights out", False, "smart-home", "massive:1"),
        ("is it raining", True, "general", "massive:2"),
        ("stock prices", True, "general", "massive:3"),
    ]
    assert records[0]["split"] == assign_split("massive:1")


def test_build_is_deterministic(inputs, tmp_path, tokenizer):
    build(inputs, tmp_path / "one", tokenizer)
    build(inputs, tmp_path / "two", tokenizer)

    one = (tmp_path / "one" / "manifest.json").read_bytes()
    assert one == (tmp_path / "two" / "manifest.json").read_bytes()


def test_reserved_names_match_whole_words(inputs, tmp_path, tokenizer):
    number = next(n for n in range(300, 400) if assign_split(f"massive:{n}") == "train")
    massive = inputs[0] / "massive-en" / "1.1" / "data" / "en-US.jsonl"
    massive.write_text(
        massive.read_text() + massive_line(number, "iot_wemo_on", "sumppump-7b on")
    )

    _, data = build(inputs, tmp_path / "out", tokenizer)

    assert "sumppump-7b on" in {record["text"] for record in data["commands"]}
