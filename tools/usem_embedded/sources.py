"""The pinned, redistributable sources of the dataset."""

import hashlib
import shutil
import subprocess
import tarfile
import urllib.request
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from usem_embedded.embed import sha256_file
from usem_embedded.export import write_json

Sector = Literal[
    "smart-home",
    "industrial-maintenance",
    "robotics",
    "edge-diagnostics",
    "device-configuration",
    "general",
]
ALLOWED_LICENSES = {
    "Apache-2.0",
    "MIT",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "EPL-2.0",
    "public-domain",
}

ESP_IDF_DIAGNOSTIC_PATHS = (
    "api-guides/core_dump",
    "api-guides/fatal-errors",
    "api-guides/app_trace",
    "api-reference/system/heap_debug",
    "api-reference/system/log",
    "api-guides/performance",
)
ZEPHYR_DIAGNOSTIC_PATHS = ("services/logging", "services/debugging", "services/shell")


class SourceError(ValueError):
    """A source that may not be used as pinned."""


@dataclass(frozen=True)
class Source:
    name: str
    sector: Sector
    kind: Literal["git", "url", "hf"]
    location: str
    revision: str
    license: str
    sha256: str | None
    include: tuple[str, ...]


def _doe(handbook: str, file: str, sha256: str) -> Source:
    return Source(
        name=f"doe-hdbk-{handbook}",
        sector="industrial-maintenance",
        kind="url",
        location=f"https://www.energy.gov/sites/default/files/2026-04/{file}",
        revision="2026-04",
        license="public-domain",
        sha256=sha256,
        include=(),
    )


SOURCES: tuple[Source, ...] = (
    Source(
        name="esp-idf-docs",
        sector="device-configuration",
        kind="git",
        location="https://github.com/espressif/esp-idf.git",
        revision="880a203ae603d08a94d06aa01e0d6761958e5e9e",  # v5.5.6
        license="Apache-2.0",
        sha256=None,
        include=("/LICENSE", "/docs/en/**/*.rst"),
    ),
    Source(
        name="zephyr-docs",
        sector="device-configuration",
        kind="git",
        location="https://github.com/zephyrproject-rtos/zephyr.git",
        revision="41d10b59730406bbab4ca9f1fbbe9e96aafb4966",  # v4.5.0
        license="Apache-2.0",
        sha256=None,
        include=("/LICENSE", "/doc/**/*.rst", "/drivers/**/*.rst"),
    ),
    Source(
        name="ros2-docs",
        sector="robotics",
        kind="git",
        location="https://github.com/ros2/ros2_documentation.git",
        revision="d78ef6bdea448272b9124656598e49ca1d053e02",  # rolling
        license="CC-BY-4.0",
        sha256=None,
        include=("/LICENSE", "/source/**/*.rst"),
    ),
    Source(
        name="openhab-docs",
        sector="smart-home",
        kind="git",
        location="https://github.com/openhab/openhab-docs.git",
        revision="ee995ef0b742050520c3f3e4946d9f7ea03af22d",  # main
        license="EPL-2.0",
        sha256=None,
        include=(
            "/LICENSE",
            "/src/concepts/**/*.md",
            "/src/configuration/**/*.md",
            "/src/tutorial/**/*.md",
        ),
    ),
    _doe(
        "1011-v1",
        "DOE-HDBK-1011-92_VOL1.pdf",
        "6b70b143a998b6f5d006dabbfbf0c29c857a8ed2a3b74e43b1fd98b59106fdf7",
    ),
    _doe(
        "1011-v2",
        "DOE-HDBK-1011-92_VOL2.pdf",
        "abf058fd57df0b10d8e815c64335af25e4c90abe3a562b1470cb823bdbea25c1",
    ),
    _doe(
        "1011-v3",
        "DOE-HDBK-1011-92_VOL3.pdf",
        "52986c616d1892960d013cd01694704c8c3f658d20f8074abc4c4ff10d7ea18a",
    ),
    _doe(
        "1011-v4",
        "DOE-HDBK-1011-92_VOL4.pdf",
        "061802bb0f89583a5efbce7514fb3b49afe915caffd5f4a5a5c74bbefa2093dd",
    ),
    _doe(
        "1013-v1",
        "DOE-HDBK-1013-92-VOL1.pdf",
        "da491ea2d042a857b146e5ae0531b81a7833d9cae1080ca24630a50d5f6fcd32",
    ),
    _doe(
        "1013-v2",
        "DOE-HDBK-1013-92-VOL2.pdf",
        "def9cbd98d40f56dd78c508ae4564ce2afabfe6c1ab8d74c458353009f3083a6",
    ),
    _doe(
        "1018-v1",
        "DOE-HDBK-1018-93_VOL1.pdf",
        "c1e37601164acf95cbaecad93b1db9841ad8d7670bf30a4fdd6ff0a87c6a0070",
    ),
    _doe(
        "1018-v2",
        "DOE-HDBK-1018-93_VOL2.pdf",
        "f569f8de24e0c9b23fa8f5c965c3d0740daa5e41db0f029ad8e3893d3fd9e2fd",
    ),
    Source(
        name="massive-en",
        sector="smart-home",
        kind="url",
        location="https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz",
        revision="1.1",
        license="CC-BY-4.0",
        sha256="4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577",
        include=("1.1/data/en-US.jsonl", "1.1/LICENSE"),
    ),
    Source(
        name="squad-dev",
        sector="general",
        kind="hf",
        location="rajpurkar/squad",
        revision="7b6d24c440a36b6815f21b70d25016731768db1f",
        license="CC-BY-SA-4.0",
        sha256=None,
        include=("plain_text/validation-00000-of-00001.parquet", "README.md"),
    ),
)


def sector_of(source: Source, document: str) -> Sector:
    """The sector of one manual document, given its path inside the source."""
    if source.name == "esp-idf-docs":
        relative = document.removeprefix("docs/en/")
        if relative.startswith(ESP_IDF_DIAGNOSTIC_PATHS):
            return "edge-diagnostics"
    if source.name == "zephyr-docs" and document.removeprefix("doc/").startswith(
        ZEPHYR_DIAGNOSTIC_PATHS
    ):
        return "edge-diagnostics"
    return source.sector


def _git(folder: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(folder), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _fetch_git(source: Source, folder: Path) -> None:
    if not (folder / ".git").exists():
        folder.mkdir(parents=True, exist_ok=True)
        _git(folder, "init", "--quiet")
        _git(folder, "remote", "add", "origin", source.location)
    _git(folder, "sparse-checkout", "set", "--no-cone", *source.include)
    _git(
        folder,
        "fetch",
        "--quiet",
        "--depth",
        "1",
        "--filter=blob:none",
        "origin",
        source.revision,
    )
    _git(folder, "checkout", "--quiet", "--detach", source.revision)
    head = _git(folder, "rev-parse", "HEAD")
    if head != source.revision:
        raise SourceError(
            f"{source.name}: checked out {head}, expected {source.revision}"
        )


def _fetch_url(source: Source, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / source.location.rsplit("/", 1)[-1]
    if not path.exists() or sha256_file(path) != source.sha256:
        request = urllib.request.Request(
            source.location, headers={"User-Agent": "usem-fetch"}
        )
        with urllib.request.urlopen(request) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != source.sha256:
            raise SourceError(f"{source.name}: checksum mismatch for {source.location}")
        path.write_bytes(data)
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path) as archive:
            for member in source.include:
                archive.extract(member, folder, filter="data")


def _fetch_hf(source: Source, folder: Path) -> None:
    from huggingface_hub import hf_hub_download

    for filename in source.include:
        cached = hf_hub_download(
            source.location, filename, repo_type="dataset", revision=source.revision
        )
        target = folder / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)


def fetch(source: Source, dest: Path) -> Path:
    """Fetches one source into `dest/<name>` and verifies its pin."""
    if source.license not in ALLOWED_LICENSES:
        raise SourceError(
            f"{source.name}: license {source.license} is not redistributable"
        )
    folder = dest / source.name
    {"git": _fetch_git, "url": _fetch_url, "hf": _fetch_hf}[source.kind](source, folder)
    return folder


def write_lock(sources: Iterable[Source], path: Path) -> None:
    write_json(
        path, {"sources": [asdict(s) for s in sorted(sources, key=lambda s: s.name)]}
    )
