"""The `language-*` and `edition-*` subcommands of the language editions."""

import argparse
import json
from pathlib import Path

from usem_embedded.editions import score_language, train_language
from usem_embedded.export import write_json
from usem_embedded.localize import localize, review_markdown
from usem_embedded.translate import (
    WorkItem,
    check_translations,
    count_problems,
    madlad,
    run_machine,
    work_items,
)

__all__ = ["add_commands"]


def _write_lines(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )


def read_work(path: Path) -> list[WorkItem]:
    return [
        WorkItem(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def run_language_work(args: argparse.Namespace) -> None:
    items = work_items(args.dataset)
    _write_lines(args.out, [vars(item) for item in items])
    methods = {m: sum(i.method == m for i in items) for m in ("machine", "authored")}
    print(json.dumps(methods))


def run_language_translate(args: argparse.Namespace) -> None:
    run_machine(read_work(args.work), args.language, args.out, madlad(args.language))


def run_language_check(args: argparse.Namespace) -> None:
    flagged, _ = check_translations(
        read_work(args.work), args.language, args.translations
    )
    _write_lines(args.out, flagged)
    for split, counts in sorted(count_problems(flagged).items()):
        print(split, dict(sorted(counts.items())))
    print(f"{len(flagged)} items flagged")


def run_language_build(args: argparse.Namespace) -> None:
    review = json.loads(args.review.read_text()) if args.review else None
    manifest = localize(
        args.dataset, args.translations, args.massive, args.language, args.out, review
    )
    print(json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False))


def run_language_review(args: argparse.Namespace) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(review_markdown(args.english, args.dataset), encoding="utf-8")


def run_edition_train(args: argparse.Namespace) -> None:
    train_language(
        args.language,
        args.english,
        args.dataset,
        args.models,
        args.out,
        args.dataset_revision,
    )


def run_edition_score(args: argparse.Namespace) -> None:
    scores = score_language(
        args.language, args.english, args.dataset, args.models, args.lab, args.split
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, scores)
    for size, entry in scores["sizes"].items():
        found = {
            n: entry["candidate"][n]
            for n in ("routing_accuracy", "wrong_actions", "hit_at_3")
        }
        print(size, json.dumps(found), "misses:", entry["misses"])


def add_commands(commands: argparse._SubParsersAction) -> None:
    """Register the language and edition subcommands."""
    command = commands.add_parser(
        "language-work", help="list the texts to translate into a language"
    )
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_language_work)

    command = commands.add_parser(
        "language-translate", help="machine translate the work list, resumably"
    )
    command.add_argument("--work", type=Path, required=True)
    command.add_argument("--language", required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_language_translate)

    command = commands.add_parser(
        "language-check", help="list missing, incomplete or flagged translations"
    )
    command.add_argument("--work", type=Path, required=True)
    command.add_argument("--language", required=True)
    command.add_argument("--translations", type=Path, nargs="+", required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_language_check)

    command = commands.add_parser(
        "language-build", help="build the release dataset of a language"
    )
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--translations", type=Path, nargs="+", required=True)
    command.add_argument("--massive", type=Path, required=True)
    command.add_argument("--language", required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--review", type=Path)
    command.set_defaults(run=run_language_build)

    command = commands.add_parser(
        "language-review", help="write the test texts of a built dataset to review"
    )
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--english", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_language_review)

    command = commands.add_parser(
        "edition-train", help="train and choose both editions of a language"
    )
    command.add_argument("--language", required=True)
    command.add_argument("--english", type=Path, required=True)
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--models", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--dataset-revision")
    command.set_defaults(run=run_edition_train)

    command = commands.add_parser(
        "edition-score", help="score both editions of a language on one split"
    )
    command.add_argument("--language", required=True)
    command.add_argument("--english", type=Path, required=True)
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--models", type=Path, required=True)
    command.add_argument("--lab", type=Path, required=True)
    command.add_argument("--split", choices=("validation", "test"), required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_edition_score)
