import numpy as np
import pytest

from usem_embedded.reduce import reduce_rows


@pytest.fixture
def table() -> np.ndarray:
    return np.random.default_rng(0).normal(size=(200, 64))


@pytest.mark.parametrize("width", [32, 16])
def test_reduce_shape_and_dtype(table, width):
    reduced = reduce_rows(table, width)

    assert (reduced.shape, reduced.dtype) == ((200, width), np.float32)


def test_reduce_full_width_is_identity(table):
    reduced = reduce_rows(table, 64)

    assert np.array_equal(reduced, table.astype(np.float32))


def test_reduce_is_deterministic(table):
    assert np.array_equal(reduce_rows(table, 16), reduce_rows(table, 16))


def test_reduce_keeps_most_variance():
    rng = np.random.default_rng(0)
    table = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 64))
    table += rng.normal(scale=1e-3, size=table.shape)

    reduced = reduce_rows(table, 4)

    centered = table - table.mean(axis=0)
    assert reduced.var(0).sum() / centered.var(0).sum() >= 0.999


@pytest.mark.parametrize("width", [0, 65])
def test_reduce_rejects_bad_width(table, width):
    with pytest.raises(ValueError):
        reduce_rows(table, width)
