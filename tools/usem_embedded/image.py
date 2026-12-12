"""Packed model images, little-endian, and where their bytes go.

Version 1 is what `esp-agent-pack` writes and esp-agent loads today: a 48-byte
header, the vocabulary, zero padding up to 4 bytes, then the f32 table.

Version 2 is the proposal for lower precision: a 64-byte header, the vocabulary,
the f32 scales and the table, the last two aligned to 4 bytes.

Version 3 is what `esp-agent-pack` writes today. It keeps the layout of version 2 but
the header is 72 bytes: `vocab_offset` is 72, the 4 bytes at offset 60 are a 64-bit
`fingerprint` (FNV-1a 64 of the model's content), and the 4 bytes at 68 are reserved.
The fingerprint hashes `vocab_size`, `dim`, `unk_id`, `max_chars_per_word`, `dtype`
and `scale_mode`, each as a little-endian u64, then the vocabulary, the scales and the
table. It leaves out offsets and padding.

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
|     60 |    4 | reserved `0` (version 3: `fingerprint`, 8 bytes, then 4 reserved) |

A weight is its stored value times the scale when there is one (`scale_mode` 1 or
2). The f32 scales start at `scales_offset`, one for the table or one per row in
row order, and the table is row-major.
"""

import struct
from dataclasses import dataclass

import numpy as np

from usem_embedded.quantize import Encoded, Encoding

MAGIC = b"ESPAGENT"
V1_HEADER = struct.Struct("<8s10I")
V2_HEADER = struct.Struct("<8s14I")
V3_HEADER = struct.Struct("<8s13IQI")
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
ALIGN = 4
# `dtype` and `scale_mode` of each version 2 encoding.
V2_CODES: dict[Encoding, tuple[int, int]] = {
    "f32": (0, 0),
    "f16": (1, 0),
    "int8-table": (2, 1),
    "int8-row": (2, 2),
}
V2_FIELDS = (
    "vocab_size",
    "dim",
    "unk_id",
    "max_chars_per_word",
    "vocab_offset",
    "vocab_len",
    "dtype",
    "scale_mode",
    "scales_offset",
    "scales_len",
    "table_offset",
    "table_len",
)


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


def fingerprint(
    shape: tuple[int, int, int, int], codes: tuple[int, int], *parts: bytes
) -> int:
    """The FNV-1a 64 fingerprint of a model: its `shape`, `codes`, then the byte `parts`.

    `shape` is `(vocab_size, dim, unk_id, max_chars_per_word)`, `codes` is `(dtype,
    scale_mode)`, and `parts` are the vocabulary, the scales and the table.
    """
    data = b"".join(struct.pack("<Q", field) for field in (*shape, *codes))
    hashed = FNV_OFFSET
    for byte in data + b"".join(parts):
        hashed = ((hashed ^ byte) * FNV_PRIME) & (2**64 - 1)
    return hashed


def write_image(v1: V1Header, encoded: Encoded, version: int = 1) -> bytes:
    """Version 1 for f32, version 2 otherwise. The width comes from the table.

    `version` 2 or 3 writes that version for every encoding, as `esp-agent-pack` does
    (it writes version 3). Version 1 only applies to f32.
    """
    table = encoded.data.astype(encoded.data.dtype.newbyteorder("<")).tobytes()
    scales = encoded.scales.astype("<f4").tobytes()
    shared = (v1.vocab_size, encoded.data.shape[1], v1.unk_id, v1.max_chars_per_word)
    if encoded.encoding == "f32" and version == 1:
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
    header_size = V3_HEADER.size if version == 3 else V2_HEADER.size
    scales_offset = _aligned(header_size + len(v1.vocab))
    table_offset = _aligned(scales_offset + len(scales))
    codes = V2_CODES[encoded.encoding]
    layout = (
        header_size,
        len(v1.vocab),
        *codes,
        scales_offset,
        len(scales),
        table_offset,
        len(table),
    )
    if version == 3:
        digest = fingerprint(shared, codes, v1.vocab, scales, table)
        header = V3_HEADER.pack(MAGIC, 3, *shared, *layout, digest, 0)
    else:
        header = V2_HEADER.pack(MAGIC, 2, *shared, *layout, 0)
    image = (header + v1.vocab).ljust(scales_offset, b"\0") + scales
    return image.ljust(table_offset, b"\0") + table


def read_v2(image: bytes) -> tuple[dict[str, int], Encoded]:
    """The header fields of a version 2 or 3 image by name, and its table as stored.

    A version 3 image also reports its `fingerprint`, which must be the one of its
    own content.
    """
    if len(image) < V2_HEADER.size:
        raise ValueError("the image is shorter than its header")
    magic, version = struct.unpack_from("<8sI", image)
    if magic != MAGIC or version not in (2, 3):
        raise ValueError("not a version 2 or 3 model image")
    if version == 3:
        if len(image) < V3_HEADER.size:
            raise ValueError("the image is shorter than its header")
        magic, _, *values, print_id, _reserved = V3_HEADER.unpack_from(image)
    else:
        magic, _, *values = V2_HEADER.unpack_from(image)
        print_id = None
    header = dict(zip(V2_FIELDS, values, strict=False))
    encodings = {codes: name for name, codes in V2_CODES.items()}
    codes = (header["dtype"], header["scale_mode"])
    if codes not in encodings:
        raise ValueError(f"unknown dtype and scale_mode {codes}")
    encoding = encodings[codes]
    rows, dim = header["vocab_size"], header["dim"]
    dtype = {"f32": "<f4", "f16": "<f2"}.get(encoding, "i1")
    table_len = rows * dim * np.dtype(dtype).itemsize
    scales_len = {"f32": 0, "f16": 0, "int8-table": 4, "int8-row": 4 * rows}[encoding]
    if (header["table_len"], header["scales_len"]) != (table_len, scales_len):
        raise ValueError("a region does not have the size of its rows and width")
    regions = (
        (header["vocab_offset"], header["vocab_len"]),
        (header["scales_offset"], scales_len),
        (header["table_offset"], table_len),
    )
    if max(offset + length for offset, length in regions) > len(image):
        raise ValueError("a region ends past the image")
    offset = header["scales_offset"]
    if print_id is not None:
        shape = (rows, dim, header["unk_id"], header["max_chars_per_word"])
        vocab = image[header["vocab_offset"] :][: header["vocab_len"]]
        content = (
            vocab,
            image[offset:][:scales_len],
            image[header["table_offset"] :][:table_len],
        )
        if print_id != fingerprint(shape, codes, *content):
            raise ValueError("the fingerprint is not the one of the content")
        header["fingerprint"] = print_id
    scales = np.frombuffer(image, "<f4", scales_len // 4, offset).astype(np.float32)
    table = np.frombuffer(image, dtype, rows * dim, header["table_offset"])
    stored = table.reshape(rows, dim).astype(np.dtype(dtype).newbyteorder("="))
    return header, Encoded(encoding, stored, scales)


def breakdown(image: bytes) -> dict[str, int]:
    """The bytes of every part of an image of either version, and their total."""
    version, vocab_len = (struct.unpack_from("<I", image, at)[0] for at in (8, 32))
    if version == 1:
        header, scales = V1_HEADER.size, 0
        table = struct.unpack_from("<I", image, 40)[0]
    else:
        header = V3_HEADER.size if version == 3 else V2_HEADER.size
        scales, table = (struct.unpack_from("<I", image, at)[0] for at in (48, 56))
    return {
        "header": header,
        "vocab": vocab_len,
        "padding": len(image) - header - vocab_len - scales - table,
        "scales": scales,
        "table": table,
        "total": len(image),
    }
