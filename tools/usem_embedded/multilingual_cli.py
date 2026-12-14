"""The `multilingual-*` subcommands of the shared multilingual models."""

import argparse
import json
from pathlib import Path

from usem_embedded.export import write_json
from usem_embedded.multilingual import score_multilingual, train_multilingual
from usem_embedded.multilingual_data import LANGUAGES, build_multilingual

__all__ = ["add_commands"]


def run_multilingual_data(args: argparse.Namespace) -> None:
    folders = {code: args.sources / f"usem-corpus-{code}" for code in LANGUAGES}
    manifest = build_multilingual(folders, args.out)
    print(json.dumps({"dropped": manifest["dropped"]}))


def run_multilingual_train(args: argparse.Namespace) -> None:
    train_multilingual(
        args.dataset, args.releases, args.reference, args.out, args.dataset_revision
    )


def run_multilingual_score(args: argparse.Namespace) -> None:
    scores = score_multilingual(
        args.dataset, args.releases, args.reference, args.lab, args.split
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, scores)
    for size, entry in scores["sizes"].items():
        print(size, "misses:", entry["misses"])


def add_commands(commands: argparse._SubParsersAction) -> None:
    """Register the multilingual subcommands."""
    command = commands.add_parser(
        "multilingual-data", help="combine the six language datasets into one"
    )
    command.add_argument("--sources", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_multilingual_data)

    command = commands.add_parser(
        "multilingual-train", help="train and choose both multilingual models"
    )
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--releases", type=Path, required=True)
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--dataset-revision")
    command.set_defaults(run=run_multilingual_train)

    command = commands.add_parser(
        "multilingual-score", help="score both multilingual models on one split"
    )
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--releases", type=Path, required=True)
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--lab", type=Path, required=True)
    command.add_argument("--split", choices=("validation", "test"), required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_multilingual_score)
