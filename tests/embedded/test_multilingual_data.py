import json

import pytest

from conftest import command, write_dataset, write_jsonl
from usem_embedded import editions
from usem_embedded import multilingual_cli as cli
from usem_embedded import multilingual_data as data
from usem_embedded.embed import ModelError
from usem_embedded.split import read_records


@pytest.fixture
def sources(tmp_path, monkeypatch):
    """Two languages with the same records. Pinned checksums are tested elsewhere."""
    monkeypatch.setattr(data, "LANGUAGES", ("en", "it"))
    monkeypatch.setattr(cli, "LANGUAGES", data.LANGUAGES)
    monkeypatch.setattr(data, "check_datasets", lambda *args: None)
    folders = {}
    for code in ("en", "it"):
        folder = write_dataset(tmp_path / f"usem-corpus-{code}")
        lock = folder / "sources.lock.json"
        lock.write_text("{}")
        manifest = {
            "language": code,
            "files": {
                path.relative_to(folder).as_posix(): data.sha256_file(path)
                for path in sorted((folder / "data").glob("*.jsonl"))
            },
            "sources_lock_sha256": data.sha256_file(lock),
        }
        (folder / "manifest.json").write_text(json.dumps(manifest))
        (folder / "LICENSES").mkdir()
        (folder / "LICENSES/a.txt").write_text("license")
        if code != "en":
            (folder / "baseline.json").write_text('["ciao"]')
        folders[code] = folder
    digest = data.sha256_file(folders["en"] / "LICENSES/a.txt")
    monkeypatch.setattr(data, "CORPUS_EN_LICENSE_SHA256", {"a.txt": digest})
    return folders


def edit_commands(folder, change):
    path = folder / "data/commands.jsonl"
    write_jsonl(path, change(read_records(path)))


def test_every_language_keeps_its_own_folder_and_records(sources, tmp_path):
    out = tmp_path / "out"
    manifest = data.build_multilingual(sources, out)

    for code, folder in sources.items():
        for path in (folder / "data").glob("*.jsonl"):
            assert read_records(out / code / "data" / path.name) == read_records(path)
        assert f"{code}/data/commands.jsonl" in manifest["files"]
    assert len(json.loads((out / "en/baseline.json").read_text())) == 33
    assert json.loads((out / "it/baseline.json").read_text()) == ["ciao"]
    assert (out / "LICENSES/a.txt").read_text() == "license"
    assert manifest["language"] == "multilingual"
    assert manifest["dropped"] == {"en": 0, "it": 0}
    assert json.loads((out / "manifest.json").read_text()) == manifest


def test_rebuild_ignores_files_outside_its_payload(sources, tmp_path, monkeypatch):
    out = tmp_path / "out"
    original = data.build_multilingual(sources, out)
    digest = data.sha256_file(out / "manifest.json")
    monkeypatch.setattr(data, "CORPUS_MULTILINGUAL_MANIFEST_SHA256", digest)
    (out / "README.md").write_text("Dataset card")
    (out / "LICENSES/local.txt").write_text("Local notes")

    rebuilt = data.build_multilingual(sources, out)

    assert rebuilt == original
    data.check_multilingual(out)
    assert (out / "README.md").read_text() == "Dataset card"
    assert (out / "LICENSES/local.txt").read_text() == "Local notes"


@pytest.mark.parametrize("symlink", [False, True])
def test_cli_refuses_output_that_aliases_a_source(sources, tmp_path, run_cli, symlink):
    source = sources["it"]
    manifest = source / "manifest.json"
    original = manifest.read_bytes()
    out = source
    if symlink:
        out = tmp_path / "alias"
        out.symlink_to(source, target_is_directory=True)

    with pytest.raises(ModelError, match="overlaps source dataset"):
        run_cli("multilingual-data", sources=tmp_path, out=out)

    assert manifest.read_bytes() == original
    assert not (source / "en").exists()


def test_cli_uses_only_manifest_listed_source_tables(
    sources, tmp_path, monkeypatch, run_cli
):
    monkeypatch.setattr(data, "check_datasets", editions.check_datasets)
    for code, folder in sources.items():
        digest = data.sha256_file(folder / "manifest.json")
        monkeypatch.setitem(editions.EDITION_MANIFEST_SHA256, code, digest)
    baseline = data.sha256_file(sources["it"] / "baseline.json")
    monkeypatch.setitem(editions.EDITION_BASELINE_SHA256, "it", baseline)
    path = sources["en"] / "data/local-notes.jsonl"
    write_jsonl(path, [command("extra", "local note", "train")])
    out = tmp_path / "out"

    run_cli("multilingual-data", sources=tmp_path, out=out)

    manifest = json.loads((out / "manifest.json").read_text())
    assert "local-notes" not in manifest["counts"]["en"]
    assert "en/data/local-notes.jsonl" not in manifest["files"]
    assert not (out / "en/data/local-notes.jsonl").exists()
    assert "en/data/commands.jsonl" in manifest["files"]


def test_cli_copies_only_pinned_source_licenses(sources, tmp_path, run_cli):
    (sources["en"] / "LICENSES/local.txt").write_text("Local notes")
    out = tmp_path / "out"

    run_cli("multilingual-data", sources=tmp_path, out=out)

    manifest = json.loads((out / "manifest.json").read_text())
    assert "LICENSES/a.txt" in manifest["files"]
    assert "LICENSES/local.txt" not in manifest["files"]
    assert not (out / "LICENSES/local.txt").exists()


def test_cli_refuses_a_modified_source_license_before_writing(
    sources, tmp_path, run_cli
):
    (sources["en"] / "LICENSES/a.txt").write_text("Different license")
    out = tmp_path / "out"

    with pytest.raises(ModelError, match=r"checksum mismatch for .*LICENSES/a\.txt"):
        run_cli("multilingual-data", sources=tmp_path, out=out)

    assert not out.exists()


def test_a_train_command_held_out_in_another_language_is_dropped(sources, tmp_path):
    edit_commands(sources["en"], lambda r: [*r, command("rock", "Play  Rock", "train")])
    edit_commands(sources["it"], lambda r: [*r, command("other", "play rock", "test")])
    # `other` is absent from English, so no id is in two splits.
    out = tmp_path / "out"
    manifest = data.build_multilingual(sources, out)

    assert manifest["dropped"] == {"en": 1, "it": 0}
    ids = {
        code: {r["id"] for r in read_records(out / code / "data/commands.jsonl")}
        for code in sources
    }
    assert "rock" not in ids["en"]
    assert "other" in ids["it"]


@pytest.mark.parametrize("table", ["passages", "queries"])
def test_a_leaking_passage_or_query_stops_the_build(sources, tmp_path, table):
    path = sources["it"] / f"data/{table}.jsonl"
    held_out = next(
        r
        for r in read_records(sources["en"] / f"data/{table}.jsonl")
        if r["split"] == "test"
    )
    leak = held_out | {"id": "leak", "split": "train"}
    others = [r for r in read_records(path) if r["id"] != held_out["id"]]
    write_jsonl(path, [*others, leak])
    with pytest.raises(ModelError, match="leak"):
        data.build_multilingual(sources, tmp_path / "out")


def test_a_translation_in_another_split_stops_the_build(sources, tmp_path):
    edit_commands(
        sources["it"],
        lambda records: [
            r | {"split": "train"} if r["id"] == "cmd-rover" else r for r in records
        ],
    )
    with pytest.raises(ModelError, match="cmd-rover"):
        data.build_multilingual(sources, tmp_path / "out")


@pytest.mark.parametrize("changed", ["it/data/queries.jsonl", "manifest.json"])
def test_check_refuses_a_changed_file(sources, tmp_path, monkeypatch, changed):
    out = tmp_path / "out"
    data.build_multilingual(sources, out)
    digest = data.sha256_file(out / "manifest.json")
    monkeypatch.setattr(data, "CORPUS_MULTILINGUAL_MANIFEST_SHA256", digest)
    data.check_multilingual(out)
    (out / changed).write_bytes((out / changed).read_bytes() + b" ")
    with pytest.raises(ModelError, match="checksum mismatch"):
        data.check_multilingual(out)
