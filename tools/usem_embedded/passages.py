"""Manual documents to passages of at most 128 Potion tokens."""

import re
from pathlib import Path

from tokenizers import Tokenizer

from usem_embedded.sources import Source, sector_of

MAX_PASSAGE_TOKENS = 128
MIN_PASSAGE_TOKENS = 12

# Documents about the projects themselves, not about devices.
EXCLUDED_PATHS = {
    "esp-idf-docs": (
        "docs/en/contribute/",
        "docs/en/COPYRIGHT",
        "docs/en/about",
        "docs/en/versions",
    ),
    "zephyr-docs": ("doc/contribute/", "doc/project/", "doc/releases/"),
    "ros2-docs": (
        "source/Releases",
        "source/The-ROS2-Project",
        "source/Integrations-and-related",
        "source/Citations",
        "source/Contact",
    ),
}

# Manuals that only the held-out test split sees.
RESERVED_DOCUMENTS = frozenset(
    {
        "esp-idf-docs:docs/en/api-reference/peripherals/twai.rst",
        "esp-idf-docs:docs/en/api-guides/core_dump.rst",
        "zephyr-docs:doc/hardware/peripherals/w1.rst",
        "zephyr-docs:doc/services/debugging/gdbstub.rst",
        "ros2-docs:source/Developer-Tools/Launch/Creating-Launch-Files.rst",
        (
            "ros2-docs:source/ROS-Framework/interfaces/topics/Working-with-topics/"
            "Configuring-QoS-Overrides.rst"
        ),
        "openhab-docs:src/configuration/persistence.md",
        "openhab-docs:src/concepts/units-of-measurement.md",
        "doe-hdbk-1013-v1:IC-03",
        "doe-hdbk-1018-v2:ME-04",
    }
)

_BODY_DIRECTIVES = frozenset(
    [
        "admonition",
        "attention",
        "caution",
        "danger",
        "details",
        "dropdown",
        "group-tab",
        "hint",
        "important",
        "note",
        "only",
        "seealso",
        "tab",
        "tabs",
        "tip",
        "warning",
    ]
)
_ADORNMENT = re.compile(r"^([=\-^~\"'*+#:._`])\1{2,}\s*$")
_ITEM = re.compile(r"^\s*([-*+]|#\.|\d+[.)])\s+")


def _clean_rst(text: str) -> str:
    text = re.sub(r":[\w:+-]+:`([^`<]+?)\s*<[^`>]*>`", r"\1", text)
    text = re.sub(r":[\w:+-]+:`~?([^`]+)`", r"\1", text)
    text = re.sub(r"``([^`]+)``", r"\1", text)
    text = re.sub(r"`([^`<]+?)\s*<[^`>]*>`__?", r"\1", text)
    text = re.sub(r"`([^`]+)`_{0,2}", r"\1", text)
    text = re.sub(r"\{IDF_TARGET_NAME\}", "ESP32", text)
    text = re.sub(r"\{IDF_TARGET_[A-Z0-9_]+\}", "esp32", text)
    text = re.sub(r"\[[#\d*]+\]_", "", text)
    text = re.sub(r"\|([\w -]+)\|", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)\*([^*\s][^*]*)\*(?!\w)", r"\1", text)
    return re.sub(r"::$", ":", " ".join(text.split()))


def _clean_markdown(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", text)
    text = re.sub(r"<[^>]+>|\{:[^}]*\}", "", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)[*_]([^*_\s][^*_]*)[*_](?!\w)", r"\1", text)
    return " ".join(text.split())


class _Sections:
    """Collects paragraphs under the heading path that is open."""

    def __init__(self, clean):
        self.clean = clean
        self.path: list[str] = []
        self.sections: list[tuple[list[str], list[str]]] = [([], [])]
        self.lines: list[str] = []

    def flush(self) -> None:
        paragraph = self.clean(" ".join(self.lines))
        if paragraph:
            self.sections[-1][1].append(paragraph)
        self.lines = []

    def open(self, level: int, title: str) -> None:
        self.flush()
        self.path = [*self.path[:level], self.clean(title)]
        self.sections.append((self.path, []))

    def add(self, line: str) -> None:
        if _ITEM.match(line):
            self.flush()
            line = _ITEM.sub("", line)
        self.lines.append(line.strip())

    def result(self) -> list[tuple[list[str], str]]:
        self.flush()
        return [(path, " ".join(parts)) for path, parts in self.sections if parts]


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _rst_sections(text: str) -> list[tuple[list[str], str]]:
    lines = text.expandtabs(4).splitlines()
    sections = _Sections(_clean_rst)
    styles: list[tuple[str, bool]] = []
    skip_deeper_than: int | None = None
    in_table = False
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        index += 1
        if skip_deeper_than is not None:
            if not stripped or _indent(line) > skip_deeper_than:
                continue
            skip_deeper_than = None
        if re.match(r"^=+( +=+)+$", stripped):
            sections.flush()
            in_table = not (
                in_table and (index >= len(lines) or not lines[index].strip())
            )
            continue
        if in_table or stripped.startswith(("+-", "+=", "|")):
            continue
        if not stripped:
            sections.flush()
            continue
        if _ADORNMENT.match(stripped):
            continue
        following = lines[index].strip() if index < len(lines) else ""
        if _ADORNMENT.match(following) and not sections.lines:
            overline = index >= 2 and bool(_ADORNMENT.match(lines[index - 2].strip()))
            style = (following[0], overline)
            if style not in styles:
                styles.append(style)
            sections.open(styles.index(style), stripped)
            index += 1
            continue
        if stripped == ".." or stripped.startswith(".. "):
            sections.flush()
            directive = re.match(r"\.\. ([\w:-]+)::", stripped)
            if directive and directive.group(1) in _BODY_DIRECTIVES:
                # Drop the argument and options; the indented body is ordinary text.
                while index < len(lines) and re.match(r"\s+:[\w-]+:", lines[index]):
                    index += 1
            else:
                skip_deeper_than = _indent(line)
            continue
        if re.match(r"^:[\w -]+:(\s|$)", stripped):
            continue
        sections.add(line)
        if stripped.endswith("::"):
            sections.flush()
            skip_deeper_than = _indent(line)
    return sections.result()


def _markdown_sections(text: str) -> list[tuple[list[str], str]]:
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    sections = _Sections(_clean_markdown)
    fence = None
    for line in text.splitlines():
        stripped = line.strip()
        marker = re.match(r"(`{3,}|~{3,})", stripped)
        if fence:
            if stripped.startswith(fence):
                fence = None
            continue
        if marker:
            sections.flush()
            fence = marker.group(1)
            continue
        heading = re.match(r"(#{1,6})\s+(.*)", line)
        if heading:
            sections.open(len(heading.group(1)) - 1, heading.group(2))
        elif not stripped:
            sections.flush()
        elif not stripped.startswith(("|", ":::", "[[")) and not re.match(
            r"\[[^\]]+\]:", stripped
        ):
            sections.add(re.sub(r"^\s*>\s?", "", line))
    return sections.result()


def _split_header(header: str) -> tuple[str, str]:
    """A DOE page header is a module title and an upper case section, in either order."""
    words = header.split()
    caps = [word == word.upper() for word in words]
    leading = next((i for i, upper in enumerate(caps) if not upper), len(words))
    trailing = next(
        (i for i, upper in enumerate(reversed(caps)) if not upper), len(words)
    )
    if trailing >= leading:
        return " ".join(words[: len(words) - trailing]), " ".join(
            words[len(words) - trailing :]
        )
    return " ".join(words[leading:]), " ".join(words[:leading])


def pdf_sections(pages: list[str]) -> dict[str, list[tuple[list[str], str]]]:
    """Groups the text of DOE handbook pages by module code and section header."""
    titles: dict[str, str] = {}
    modules: dict[str, list[tuple[list[str], str]]] = {}
    for page in pages:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        footer = re.search(r"(ES|IC|ME)-\d{2}", lines[-1]) if lines else None
        if not footer or "Rev" not in lines[-1]:
            continue
        code = footer.group(0)
        title, section = _split_header(
            re.sub(r"DOE-HDBK-\d{4}/\d-\d{2}", " ", lines[0])
        )
        if re.search(r"CONTENTS|LIST OF|OBJECTIVES|REFERENCES", section):
            continue
        path = [titles.setdefault(code, title or code), section.title()]
        body = [
            line for line in lines[1:-1] if not re.match(r"(Figure|Table) \d", line)
        ]
        text = " ".join(re.sub(r"(\w)-\n(\w)", r"\1\2", "\n".join(body)).split())
        sections = modules.setdefault(code, [])
        if sections and sections[-1][0] == path:
            sections[-1] = (path, f"{sections[-1][1]} {text}")
        elif text:
            sections.append((path, text))
    return modules


def _cut(text: str, tokenizer: Tokenizer) -> list[str]:
    """Cuts a section at sentence boundaries, then at words for oversized sentences."""

    def count(part: str) -> int:
        return len(tokenizer.encode(part, add_special_tokens=False).ids)

    units: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", text):
        if count(sentence) <= MAX_PASSAGE_TOKENS:
            units.append(sentence)
            continue
        piece: list[str] = []
        for word in sentence.split():
            if piece and count(" ".join([*piece, word])) > MAX_PASSAGE_TOKENS:
                units.append(" ".join(piece))
                piece = []
            piece.append(word)
        units.append(" ".join(piece))
    passages: list[str] = []
    current: list[str] = []
    size = 0
    for unit in units:
        length = count(unit)
        if current and size + length > MAX_PASSAGE_TOKENS:
            passages.append(" ".join(current))
            current, size = [], 0
        current.append(unit)
        size += length
    if current:
        passages.append(" ".join(current))
    return [
        passage
        for passage in passages
        if MIN_PASSAGE_TOKENS <= count(passage) <= MAX_PASSAGE_TOKENS
        and sum(c.isalpha() or c.isspace() for c in passage) >= len(passage) / 2
    ]


def to_passages(
    doc_path: Path, source: Source, tokenizer: Tokenizer, document: str | None = None
) -> list[dict]:
    """The passages of one RST, Markdown or PDF file."""
    relative = document or doc_path.name
    if doc_path.suffix == ".pdf":
        from pypdf import PdfReader

        pages = [page.extract_text() or "" for page in PdfReader(doc_path).pages]
        documents = pdf_sections(pages)
    else:
        parse = _markdown_sections if doc_path.suffix == ".md" else _rst_sections
        documents = {relative: parse(doc_path.read_text(encoding="utf-8"))}
    records = []
    for name, sections in documents.items():
        identifier = f"{source.name}:{name}"
        texts = [
            (path, text)
            for path, section in sections
            for text in _cut(section, tokenizer)
        ]
        for number, (path, text) in enumerate(texts):
            records.append(
                {
                    "id": f"{identifier}#{number:03}",
                    "source": source.name,
                    "sector": sector_of(source, relative),
                    "document": identifier,
                    "section_path": path,
                    "text": text,
                    "license": source.license,
                }
            )
    return records
