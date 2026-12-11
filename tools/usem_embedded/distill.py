"""Student rows distilled from the teacher, following the model2vec method."""

from collections.abc import Callable, Sequence

import numpy as np

from usem_embedded.pins import DIM, TRAIN_SEED
from usem_embedded.vocab import VocabPlan

BATCH = 256


def teacher_encoder(repo: str, revision: str) -> Callable[[Sequence[str]], np.ndarray]:
    """Passes each token alone through the teacher and mean pools its outputs."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    if tokenizer is None:
        raise ValueError(f"{repo} has no tokenizer")
    model = AutoModel.from_pretrained(repo, revision=revision)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    vocab = tokenizer.get_vocab()
    pad_id = tokenizer.pad_token_id

    def ids(token: str) -> list[int]:
        # A teacher subword such as "##heat" must keep its own id.
        if token in vocab:
            pieces = [vocab[token]]
        else:
            pieces = tokenizer(token, add_special_tokens=False)["input_ids"]
        return [tokenizer.cls_token_id, *pieces, tokenizer.sep_token_id]

    def encode(tokens: Sequence[str]) -> np.ndarray:
        outputs = []
        for start in range(0, len(tokens), BATCH):
            batch = [ids(token) for token in tokens[start : start + BATCH]]
            width = max(map(len, batch))
            input_ids = torch.tensor(
                [row + [pad_id] * (width - len(row)) for row in batch]
            )
            mask = torch.tensor(
                [[1] * len(row) + [0] * (width - len(row)) for row in batch]
            )
            with torch.inference_mode():
                hidden = model(
                    input_ids=input_ids.to(device), attention_mask=mask.to(device)
                ).last_hidden_state.cpu()
            weights = mask.unsqueeze(-1)
            outputs.append(((hidden * weights).sum(1) / weights.sum(1)).numpy())
        return np.concatenate(outputs)

    return encode


def distill_rows(
    plan: VocabPlan,
    teacher_repo: str,
    teacher_revision: str,
    dim: int = DIM,
    sif_coefficient: float = 1e-4,
    encode: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> np.ndarray:
    """Teacher vectors, reduced with PCA and weighted by Zipf frequency (SIF)."""
    from sklearn.decomposition import PCA

    encode = encode or teacher_encoder(teacher_repo, teacher_revision)
    vectors = encode(plan.tokens)
    reduced = PCA(n_components=dim, random_state=TRAIN_SEED).fit_transform(vectors)
    inverse_rank = 1.0 / (np.asarray(plan.ranks) + 2.0)
    probability = inverse_rank / inverse_rank.sum()
    weights = sif_coefficient / (sif_coefficient + probability)
    return (reduced * weights[:, None]).astype(np.float32)
