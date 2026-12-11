import json
from typing import Any

import pytest

from usem_embedded.sources import (
    SOURCES,
    Source,
    SourceError,
    fetch,
    sector_of,
    write_lock,
)


def source(tmp_path, **overrides) -> Source:
    file = tmp_path / "manual.txt"
    file.write_text("Check the fuse.")
    fields: dict[str, Any] = {
        "name": "manual",
        "sector": "industrial-maintenance",
        "kind": "url",
        "location": file.as_uri(),
        "revision": "1",
        "license": "public-domain",
        "sha256": "0" * 64,
        "include": (),
    }
    return Source(**(fields | overrides))


def test_rejects_disallowed_license(tmp_path):
    with pytest.raises(SourceError, match="CC-BY-NC-SA-4.0"):
        fetch(source(tmp_path, license="CC-BY-NC-SA-4.0"), tmp_path / "out")


def test_url_checksum_mismatch_raises(tmp_path):
    with pytest.raises(SourceError, match="checksum"):
        fetch(source(tmp_path), tmp_path / "out")


def test_lock_is_sorted_and_complete(tmp_path):
    first = source(tmp_path, name="b")
    second = source(tmp_path, name="a")

    write_lock((first, second), tmp_path / "lock.json")

    entries = json.loads((tmp_path / "lock.json").read_text())["sources"]
    assert [entry["name"] for entry in entries] == ["a", "b"]
    assert set(entries[0]) == set(Source.__dataclass_fields__)


@pytest.mark.parametrize(
    ("name", "document", "sector"),
    [
        ("esp-idf-docs", "docs/en/api-reference/system/log.rst", "edge-diagnostics"),
        (
            "esp-idf-docs",
            "docs/en/api-guides/performance/speed.rst",
            "edge-diagnostics",
        ),
        (
            "esp-idf-docs",
            "docs/en/api-reference/peripherals/gpio.rst",
            "device-configuration",
        ),
        ("zephyr-docs", "doc/services/shell/index.rst", "edge-diagnostics"),
        ("zephyr-docs", "doc/hardware/peripherals/i2c.rst", "device-configuration"),
        ("ros2-docs", "source/Tutorials.rst", "robotics"),
    ],
)
def test_sector_follows_the_document_path(name, document, sector):
    found = next(entry for entry in SOURCES if entry.name == name)

    assert sector_of(found, document) == sector
