import numpy as np
import pytest

from usem_embedded.quantize import ENCODINGS, decode, encode


@pytest.fixture
def table() -> np.ndarray:
    """A zero row, a row spanning -3 to 2, then rows as large as the reference's."""
    spread = np.zeros(64)
    spread[0], spread[1] = -3.0, 2.0
    noise = np.random.default_rng(1).normal(0, 30, (20, 64))
    return np.vstack([np.zeros(64), spread, noise]).astype(np.float32)


def test_f32_is_identity(table):
    assert np.array_equal(decode(encode(table, "f32")), table)


def test_f16_error_bound(table):
    error = np.abs(decode(encode(table, "f16")) - table)

    assert np.all(error <= np.abs(table) * 2**-11 + 2**-24)


def test_f16_rejects_overflow(table):
    table[2, 0] = 70000.0

    with pytest.raises(ValueError):
        encode(table, "f16")


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("encoding", ENCODINGS)
def test_encode_rejects_non_finite_values(table, encoding, value):
    table[2, 0] = value

    with pytest.raises(ValueError, match="finite"):
        encode(table, encoding)


@pytest.mark.parametrize("encoding", ["int8-table", "int8-row"])
def test_int8_error_bound(table, encoding):
    encoded = encode(table, encoding)

    error = np.abs(decode(encoded) - table)

    assert np.all(error <= encoded.scales[:, None] / 2 + 1e-6)


def test_int8_uses_symmetric_range(table):
    # The first two rows: the -3.0 cell is the largest magnitude of the table.
    encoded = encode(table[:2], "int8-table")

    assert encoded.data[1, 0] == -127
    assert encoded.data.min() == -127


def test_int8_row_zero_row_decodes_to_zeros(table):
    encoded = encode(table, "int8-row")
    decoded = decode(encoded)

    assert encoded.scales[0] == 0
    assert np.array_equal(decoded[0], np.zeros(64))
    assert not np.isnan(decoded).any()


@pytest.mark.parametrize(
    ("encoding", "shape"),
    [("f32", (0,)), ("f16", (0,)), ("int8-table", (1,)), ("int8-row", (22,))],
)
def test_scales_shape(table, encoding, shape):
    assert encode(table, encoding).scales.shape == shape
