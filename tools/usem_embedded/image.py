"""Packed model images, little-endian, and where their bytes go.

Version 1 is what `esp-agent-pack` writes and esp-agent loads today: a 48-byte
header, the vocabulary, zero padding up to 4 bytes, then the f32 table.

Version 2 is the proposal for lower precision: a 64-byte header, the vocabulary,
the f32 scales and the table, the last two aligned to 4 bytes.

| Offset | Size | Field                                                      |
| -----: | ---: | ---------------------------------------------------------- |
|      0 |    8 | magic `b"ESPAGENT"`                                        |
|      8 |    4 | version `2`                                                |
|     12 |    4 | `vocab_size`                                               |
|     16 |    4 | `dim`                                                      |
|     20 |    4 | `unk_id`                                                   |
|     24 |    4 | `max_chars_per_word`                                       |
|     28 |    4 | `vocab_offset` (= 64)                                      |
|     32 |    4 | `vocab_len`                                                |
|     36 |    4 | `dtype`: 0 f32, 1 f16, 2 i8                                |
|     40 |    4 | `scale_mode`: 0 none, 1 table, 2 row                       |
|     44 |    4 | `scales_offset` (multiple of 4)                            |
|     48 |    4 | `scales_len` (bytes of f32 scales: 0, 4 or `vocab_size×4`) |
|     52 |    4 | `table_offset` (multiple of 4)                             |
|     56 |    4 | `table_len` (`vocab_size × dim × bytes per weight`)        |
|     60 |    4 | reserved `0`                                               |

A weight is its stored value times the scale when there is one (`scale_mode` 1 or
2). The f32 scales start at `scales_offset`, one for the table or one per row in
row order, and the table is row-major.
"""

import struct
from dataclasses import dataclass

from usem_embedded.quantize import Encoded

MAGIC = b"ESPAGENT"
V1_HEADER = struct.Struct("<8s10I")
V2_HEADER = struct.Struct("<8s14I")
ALIGN = 4
# `dtype` and `scale_mode` of each version 2 encoding.
V2_CODES = {"f16": (1, 0), "int8-table": (2, 1), "int8-row": (2, 2)}


@dataclass(frozen=True)
class V1Header:
    """What every image of one model shares, read from its version 1 image."""

    vocab_size: int
    dim: int
    unk_id: int
    max_chars_per_word: int
    vocab: bytes


def read_v1(image: bytes) -> V1Header:
    if len(image) < V1_HEADER.size:
        raise ValueError("the image is shorter than its header")
    magic, version, vocab_size, dim, unk_id, max_chars, *regions = (
        V1_HEADER.unpack_from(image)
    )
    if magic != MAGIC or version != 1:
        raise ValueError("not a version 1 model image")
    vocab_offset, vocab_len, table_offset, table_len, _reserved = regions
    if max(vocab_offset + vocab_len, table_offset + table_len) > len(image):
        raise ValueError("a region ends past the image")
    vocab = image[vocab_offset : vocab_offset + vocab_len]
    return V1Header(vocab_size, dim, unk_id, max_chars, vocab)


def _aligned(offset: int) -> int:
    return (offset + ALIGN - 1) // ALIGN * ALIGN


def write_image(v1: V1Header, encoded: Encoded) -> bytes:
    """Version 1 for f32, version 2 otherwise. The width comes from the table."""
    table = encoded.data.astype(encoded.data.dtype.newbyteorder("<")).tobytes()
    scales = encoded.scales.astype("<f4").tobytes()
    shared = (v1.vocab_size, encoded.data.shape[1], v1.unk_id, v1.max_chars_per_word)
    if encoded.encoding == "f32":
        offset = _aligned(V1_HEADER.size + len(v1.vocab))
        header = V1_HEADER.pack(
            MAGIC,
            1,
            *shared,
            V1_HEADER.size,
            len(v1.vocab),
            offset,
            len(table),
            0,
        )
        return (header + v1.vocab).ljust(offset, b"\0") + table
    scales_offset = _aligned(V2_HEADER.size + len(v1.vocab))
    table_offset = _aligned(scales_offset + len(scales))
    header = V2_HEADER.pack(
        MAGIC,
        2,
        *shared,
        V2_HEADER.size,
        len(v1.vocab),
        *V2_CODES[encoded.encoding],
        scales_offset,
        len(scales),
        table_offset,
        len(table),
        0,
    )
    image = (header + v1.vocab).ljust(scales_offset, b"\0") + scales
    return image.ljust(table_offset, b"\0") + table


def breakdown(image: bytes) -> dict[str, int]:
    """The bytes of every part of an image of either version, and their total."""
    version, vocab_len = (struct.unpack_from("<I", image, at)[0] for at in (8, 32))
    if version == 1:
        header, scales = V1_HEADER.size, 0
        table = struct.unpack_from("<I", image, 40)[0]
    else:
        header = V2_HEADER.size
        scales, table = (struct.unpack_from("<I", image, at)[0] for at in (48, 56))
    return {
        "header": header,
        "vocab": vocab_len,
        "padding": len(image) - header - vocab_len - scales - table,
        "scales": scales,
        "table": table,
        "total": len(image),
    }
