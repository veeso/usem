import json

import pytest

from conftest import write_dataset
from usem_embedded.embed import sha256_file
from usem_embedded.pins import EDITION_MACHINE_SHA256
from usem_embedded.translate import (
    Translation,
    WorkItem,
    check_translations,
    count_problems,
    identifiers,
    paragraph_id,
    problems,
    run_machine,
    work_items,
)


def test_work_items_split_machine_from_authored_text(tmp_path):
    dataset = write_dataset(tmp_path)
    path = dataset / "data" / "commands.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["source"] = "massive-en" if row["id"] == "cmd-val" else "authored"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    items = {item.id: item for item in work_items(dataset)}

    assert "cmd-val" not in items
    assert items["cmd-rover"].method == "authored"
    assert items["q-twai"].method == "authored"
    assert items["p-twai"].method == items["g1"].method == "machine"
    assert items[paragraph_id("a lamp")].split == "test"
    assert sum(i.startswith("baseline:") for i in items) == 33


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("call spi_slave_init on GPIO21", {"spi_slave_init", "GPIO21"}),
        ("把显示器连接到GPIO21引脚", {"GPIO21"}),
        ("move rover-9 in real-time", {"rover-9"}),
        ("set it to 40 percent", set()),
        ("in the 19th century and the 1950s", set()),
        ("a mid-1930s 10-county 45-minute 18th-century plan", set()),
        (
            "port 9600-8N1 on i2s-communication-mode",
            {"9600-8N1", "i2s-communication-mode"},
        ),
    ],
)
def test_identifiers(text, found):
    assert identifiers(text) == found


LONG = "The watchdog resets the chip when the main task stops responding."


@pytest.mark.parametrize(
    ("source", "translation", "language", "found"),
    [
        ("set gpio12 high", "imposta gpio12 alto", "it", []),
        ("set gpio12 high", "  ", "it", ["empty"]),
        ("set gpio12 high", "imposta gpio 12 alto", "it", ["identifiers"]),
        ("read the ESP32 chip id", "lese die ESP32-Chip-ID", "de", []),
        ("read the esp32 id", "lese die esp3-ID", "de", ["identifiers"]),
        ("read the gpio12 id", "lese die gpio12x-ID", "de", ["identifiers"]),
        ("set i2s-mode", "setze i2s-modus", "de", ["identifiers"]),
        (LONG, "Il watchdog.", "it", ["length"]),
        (LONG, LONG.upper(), "it", ["untranslated"]),
        ("turn on the lamp", "打開燈", "zh", ["traditional"]),
        ("turn on the lamp", "打开灯", "zh", []),
    ],
)
def test_problems(source, translation, language, found):
    assert problems(source, translation, language) == found


def test_run_machine_resumes_after_an_interruption(tmp_path):
    items = [WorkItem(f"p{n}", "machine", "train", "x" * (n + 1)) for n in range(5)]
    out = tmp_path / "it.jsonl"
    seen: list[str] = []

    def translate(texts):
        seen.extend(texts)
        return [Translation(text.upper(), complete=len(text) < 5) for text in texts]

    run_machine(items[:2], "it", out, translate, batch=2)
    with out.open("a", encoding="utf-8") as file:
        file.write('{"id": "p2", "te')
    run_machine(items, "it", out, translate, batch=2)

    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(r["id"] for r in records) == ["p0", "p1", "p2", "p3", "p4"]
    assert len(seen) == 5
    assert [r["id"] for r in records if not r["complete"]] == ["p4"]


def test_machine_language_is_checked_before_resume_and_use(tmp_path, monkeypatch):
    items = [WorkItem("lamp", "machine", "train", "Turn on the lamp.")]
    path = tmp_path / "machine.jsonl"

    def translate(texts):
        return [Translation("Accendi la lampada.", complete=True) for _ in texts]

    run_machine(items, "it", path, translate)
    record = json.loads(path.read_text())
    assert record.pop("language") == "it"
    with path.open("ab") as file:
        file.write(b'{"id":')
    before = path.read_bytes()
    with pytest.raises(ValueError, match="expected translation language fr, got it"):
        run_machine(items, "fr", path, translate)
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="expected translation language fr, got it"):
        check_translations(items, "fr", [path])

    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="expected translation language it, got None"):
        run_machine(items, "it", path, translate)
    with pytest.raises(ValueError, match="expected translation language it, got None"):
        check_translations(items, "it", [path])
    monkeypatch.setitem(EDITION_MACHINE_SHA256, "it", sha256_file(path))
    before = path.read_bytes()
    run_machine(items, "it", path, translate)
    assert path.read_bytes() == before
    assert check_translations(items, "it", [path])[0] == []
    with pytest.raises(ValueError, match="expected translation language fr, got None"):
        check_translations(items, "fr", [path])
    items.append(WorkItem("other", "machine", "train", "Another lamp."))
    run_machine(items, "it", path, translate)
    assert [json.loads(line)["language"] for line in path.read_text().splitlines()] == [
        "it",
        "it",
    ]


@pytest.mark.parametrize("terminated", [False, True])
def test_machine_resume_with_invalid_utf8(tmp_path, terminated):
    out = tmp_path / "zh.jsonl"
    prefix = b'{"id":"done","language":"zh"}\n{"id":"next","text":"' + "好".encode()[:2]
    out.write_bytes(prefix + (b"\n" if terminated else b""))
    items = [WorkItem("next", "machine", "test", "good")]

    def translate(texts):
        return [Translation("好", complete=True) for _ in texts]

    if terminated:
        with pytest.raises(UnicodeDecodeError):
            run_machine(items, "zh", out, translate)
        assert out.read_bytes() == prefix + b"\n"
    else:
        run_machine(items, "zh", out, translate)
        done, new = map(json.loads, out.read_text().splitlines())
        assert done == {"id": "done", "language": "zh"}
        assert new["text"] == "好"


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        ([], {"validation": {"missing": 1}, "test": {"missing": 1}}),
        (["machine"], {"validation": {"missing": 1}, "test": {"incomplete": 1}}),
        (["machine", "repair"], {}),
        (["repair", "machine"], {"test": {"incomplete": 1}}),
    ],
)
def test_check_translations_counts_and_overrides(tmp_path, order, expected):
    items = [
        WorkItem("v", "machine", "validation", "lamp"),
        WorkItem("t", "machine", "test", "lamp"),
    ]
    (tmp_path / "machine").write_text('{"id":"t","text":"lam","complete":false}\n')
    (tmp_path / "repair").write_text(
        '{"id":"t","text":"lampada"}\n{"id":"v","text":"lampada"}\n'
    )

    flagged, joined = check_translations(
        items, "it", [tmp_path / name for name in order]
    )

    assert count_problems(flagged) == expected
    if order:
        assert joined["t"]["text"] == ("lampada" if order[-1] == "repair" else "lam")
