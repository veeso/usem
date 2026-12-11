"""Narrower tables, projected from a wider one with PCA and no retraining."""

import numpy as np
from sklearn.decomposition import PCA

from usem_embedded.pins import TRAIN_SEED


def reduce_rows(table: np.ndarray, width: int) -> np.ndarray:
    """Projects the rows onto their first `width` principal components, centered.

    The full width returns the rows themselves, not a rotation of them.
    """
    if not 1 <= width <= table.shape[1]:
        raise ValueError(f"width {width} is not between 1 and {table.shape[1]}")
    if width == table.shape[1]:
        return table.astype(np.float32)
    pca = PCA(n_components=width, svd_solver="full", random_state=TRAIN_SEED)
    return pca.fit_transform(table).astype(np.float32)
