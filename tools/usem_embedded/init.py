"""Starting rows of the tailored vocabulary, taken from Potion."""

import numpy as np

from usem_embedded.embed import StaticTable
from usem_embedded.vocab import VocabPlan


def transfer_rows(plan: VocabPlan, potion: StaticTable) -> np.ndarray:
    """A kept token copies its Potion row; a new word takes the mean of its pieces."""
    rows = np.zeros((len(plan.tokens), potion.table.shape[1]), dtype=np.float32)
    for index, (token, source) in enumerate(
        zip(plan.tokens, plan.source_ids, strict=True)
    ):
        if source is None:
            pieces = [piece.id for piece in potion.tokenizer.model.tokenize(token)]
            rows[index] = potion.table[pieces].mean(axis=0)
        else:
            rows[index] = potion.table[source]
    return rows
