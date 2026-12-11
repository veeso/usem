"""Deterministic assignment of record groups to splits."""

import hashlib
from typing import Literal

from usem_embedded.pins import SPLIT_SALT

Split = Literal["train", "validation", "test"]


def stable_hash(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def assign_split(group: str) -> Split:
    """70% of the groups train, 15% validate and 15% test."""
    bucket = stable_hash(SPLIT_SALT + group) % 100
    if bucket < 70:
        return "train"
    return "validation" if bucket < 85 else "test"
