"""Lower-precision tables: F16, and symmetric INT8 with a scale per table or row."""

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

Encoding = Literal["f32", "f16", "int8-table", "int8-row"]
ENCODINGS: tuple[Encoding, ...] = get_args(Encoding)

F16_MAX = float(np.finfo(np.float16).max)
# -128 is left unused so that both signs share one scale.
INT8_MAX = 127


@dataclass(frozen=True)
class Encoded:
    """Stored weights (rows, dim) with the float32 scales that decode them."""

    encoding: Encoding
    data: np.ndarray
    scales: np.ndarray


def encode(table: np.ndarray, encoding: Encoding) -> Encoded:
    table = table.astype(np.float32)
    if not np.isfinite(table).all():
        raise ValueError("every weight must be finite")
    no_scales = np.zeros(0, dtype=np.float32)
    if encoding == "f32":
        return Encoded(encoding, table, no_scales)
    if encoding == "f16":
        if np.abs(table).max() > F16_MAX:
            raise ValueError(f"values beyond ±{F16_MAX:.0f} do not fit f16")
        return Encoded(encoding, table.astype(np.float16), no_scales)
    if encoding == "int8-table":
        peaks = np.abs(table).max().reshape(1)
    elif encoding == "int8-row":
        peaks = np.abs(table).max(axis=1)
    else:
        raise ValueError(f"unknown encoding {encoding!r}")
    scales = peaks / np.float32(INT8_MAX)
    # A scale of 0 belongs to an all-zero table or row: its codes are zeros.
    steps = np.where(scales > 0, scales, 1)[:, None]
    codes = np.clip(np.rint(table / steps), -INT8_MAX, INT8_MAX)
    return Encoded(encoding, codes.astype(np.int8), scales)


def decode(encoded: Encoded) -> np.ndarray:
    values = encoded.data.astype(np.float32)
    if encoded.scales.size:
        values *= encoded.scales[:, None]
    return values
