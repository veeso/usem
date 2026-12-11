"""Device commands from the authored families and from MASSIVE."""

import itertools
import json
import re
from pathlib import Path

import yaml

from usem_embedded.groups import assign_split, stable_hash
from usem_embedded.pins import SPLIT_SALT

FILLINGS_PER_FAMILY = 3
RESERVED_FILLINGS = 2
MASSIVE_NEGATIVE_INTENTS = frozenset(
    {
        "calendar_set",
        "cooking_recipe",
        "email_sendemail",
        "news_query",
        "play_music",
        "qa_stock",
        "transport_ticket",
        "weather_query",
    }
)


def _fillings(family: str, slots: list[str], values: dict, count: int) -> list[dict]:
    combos = itertools.product(*(values[slot] for slot in slots))
    ordered = sorted(
        combos, key=lambda combo: stable_hash(f"{family}|{'|'.join(combo)}")
    )
    return [dict(zip(slots, combo, strict=True)) for combo in ordered[:count]]


def _record(
    text: str, intent: str, sector: str, group: str, split: str, **extra
) -> dict:
    record = {
        "text": text,
        "intent": intent,
        "sector": sector,
        "group": group,
        "split": split,
        "negative": False,
    }
    return record | extra


def expand_families(path: Path) -> list[dict]:
    """Fills every template. Reserved slot values appear in test families only."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    records = []
    for intent in spec["intents"]:
        slots_of = intent.get("slots", {})
        reserved = intent.get("reserved", {})
        for number, template in enumerate(intent["templates"]):
            family = f"{intent['name']}:{number:02}"
            group = f"family:{family}"
            split = assign_split(group)
            slots = list(dict.fromkeys(re.findall(r"\{(\w+)\}", template)))
            count = FILLINGS_PER_FAMILY
            fillings = []
            if split == "test" and any(slot in reserved for slot in slots):
                values = {
                    slot: reserved.get(slot, slots_of.get(slot)) for slot in slots
                }
                fillings = _fillings(family, slots, values, RESERVED_FILLINGS)
                count = 1
            fillings += _fillings(family, slots, slots_of, count)
            for index, filling in enumerate(fillings):
                records.append(
                    _record(
                        template.format(**filling),
                        intent["name"],
                        intent["sector"],
                        group,
                        split,
                        id=f"authored:{family}:{index}",
                        family=family,
                        source="authored",
                        license="Apache-2.0",
                    )
                )
    for text in spec.get("negatives", []):
        digest = f"{stable_hash(text):08x}"
        group = f"negative:{digest}"
        # Negatives never train, so none of them is spent on the training split.
        split = "validation" if stable_hash(SPLIT_SALT + group) % 2 else "test"
        records.append(
            _record(
                text,
                "none",
                "general",
                group,
                split,
                id=f"authored:{group}",
                family=group,
                source="authored",
                license="Apache-2.0",
                negative=True,
            )
        )
    return records


def massive_commands(path: Path) -> list[dict]:
    """IoT utterances are smart-home commands; a few other intents are negatives."""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        intent = entry["intent"]
        negative = intent in MASSIVE_NEGATIVE_INTENTS
        if not negative and not intent.startswith("iot_"):
            continue
        group = f"massive:{entry['id']}"
        records.append(
            _record(
                entry["utt"],
                intent,
                "general" if negative else "smart-home",
                group,
                assign_split(group),
                id=group,
                family=group,
                source="massive-en",
                license="CC-BY-4.0",
                negative=negative,
            )
        )
    return records
