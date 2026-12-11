import os
import struct
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file

from usem_embedded.image import V1Header, breakdown, read_v1, read_v2, write_image
from usem_embedded.quantize import ENCODINGS, decode, encode

REFERENCE_DIR = os.environ.get("USEM_REFERENCE_DIR")
VOCAB = bytes(range(1, 11))
TABLE = np.linspace(-3, 2, 24, dtype=np.float32).reshape(6, 4)
V1 = V1Header(3, 4, 1, 100, b"vocab")


def v1_image(
    magic: bytes = b"ESPAGENT", version: int = 1, vocab_len: int = len(VOCAB)
) -> bytes:
    """A version 1 image: header, 10 vocabulary bytes, 2 of padding, a 6 x 4 table."""
    header = struct.pack(
        "<8s10I", magic, version, 6, 4, 1, 100, 48, vocab_len, 60, TABLE.nbytes, 0
    )
    return header + VOCAB + b"\0\0" + TABLE.tobytes()


def fields(image: bytes) -> tuple[int, ...]:
    """The u32 fields of a version 2 header."""
    return struct.unpack_from("<14I", image, 8)


def test_read_v1_round_trip():
    v1 = read_v1(v1_image())

    assert (v1.vocab_size, v1.dim, v1.unk_id, v1.max_chars_per_word) == (6, 4, 1, 100)
    assert v1.vocab == VOCAB


@pytest.mark.parametrize(
    "image",
    [
        v1_image(magic=b"ESPAGENX"),
        v1_image(version=2),
        v1_image(vocab_len=1000),
    ],
    ids=["magic", "version", "region"],
)
def test_read_v1_rejects_bad_image(image):
    with pytest.raises(ValueError):
        read_v1(image)


@pytest.mark.parametrize(
    ("encoding", "dtype", "scale_mode", "scales_len", "table_len"),
    [
        ("f16", 1, 0, 0, 48),
        ("int8-table", 2, 1, 4, 24),
        ("int8-row", 2, 2, 24, 24),
    ],
)
def test_v2_header_fields(encoding, dtype, scale_mode, scales_len, table_len):
    encoded = encode(TABLE, encoding)

    image = write_image(read_v1(v1_image()), encoded)

    version, rows, dim, unk_id, max_chars, vocab_offset, vocab_len, *rest = fields(
        image
    )
    assert image[:8] == b"ESPAGENT"
    assert (version, rows, dim, unk_id, max_chars) == (2, 6, 4, 1, 100)
    assert (vocab_offset, vocab_len) == (64, 10)
    scales_offset, table_offset = rest[2], rest[4]
    assert rest == [
        dtype,
        scale_mode,
        scales_offset,
        scales_len,
        table_offset,
        table_len,
        0,
    ]
    assert scales_offset % 4 == 0 and table_offset % 4 == 0
    assert image[64:74] == VOCAB
    assert image[scales_offset:][:scales_len] == encoded.scales.tobytes()
    assert image[table_offset:] == encoded.data.tobytes()


def test_narrow_table_sets_dim():
    image = write_image(read_v1(v1_image()), encode(TABLE[:, :2], "f32"))

    assert read_v1(image).dim == 2
    assert struct.unpack_from("<I", image, 40)[0] == 48


@pytest.mark.parametrize("encoding", ["f32", "f16", "int8-table", "int8-row"])
def test_read_v2_round_trip(encoding):
    table = np.arange(12, dtype=np.float32).reshape(3, 4) - 5
    encoded = encode(table, encoding)

    header, stored = read_v2(write_image(V1, encoded, version=2))

    assert (header["vocab_size"], header["dim"], header["unk_id"]) == (3, 4, 1)
    assert (header["max_chars_per_word"], header["vocab_len"]) == (100, 5)
    assert stored.encoding == encoding
    assert np.array_equal(decode(stored), decode(encoded))


@pytest.mark.parametrize(
    "image",
    [b"", b"ESPAGENT" + struct.pack("<I", 1) + bytes(52), v1_image()],
    ids=["empty", "version 1 header", "version 1 image"],
)
def test_read_v2_rejects_bad_image(image):
    with pytest.raises(ValueError):
        read_v2(image)


@pytest.mark.parametrize(("dtype", "scale_mode"), [(3, 0), (1, 2), (2, 0)])
def test_read_v2_rejects_unknown_encoding(dtype, scale_mode):
    image = bytearray(write_image(V1, encode(TABLE[:3], "int8-row")))
    struct.pack_into("<II", image, 36, dtype, scale_mode)

    with pytest.raises(ValueError, match="unknown dtype"):
        read_v2(bytes(image))


def test_read_v2_rejects_region_past_the_end():
    image = write_image(V1, encode(TABLE[:3], "int8-row"))

    with pytest.raises(ValueError, match="past the image"):
        read_v2(image[:-1])


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_breakdown_sums_to_total(encoding):
    encoded = encode(TABLE, encoding)
    image = write_image(read_v1(v1_image()), encoded)

    parts = breakdown(image)

    assert parts["total"] == len(image)
    assert sum(parts.values()) - parts["total"] == len(image)
    assert (parts["vocab"], parts["scales"], parts["table"]) == (
        len(VOCAB),
        encoded.scales.nbytes,
        encoded.data.nbytes,
    )


@pytest.mark.skipif(not REFERENCE_DIR, reason="USEM_REFERENCE_DIR is not set")
def test_f32_v1_matches_reference_image():
    folder = Path(REFERENCE_DIR or "")
    image = (folder / "model.bin").read_bytes()
    table = load_file(folder / "model.safetensors")["embeddings"]

    assert write_image(read_v1(image), encode(table, "f32")) == image
