from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

TINY_VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "a",
    "b",
    "e",
    "l",
    "m",
    "p",
    "##a",
    "##b",
    "##e",
    "##l",
    "##m",
    "##p",
    "lamp",
    "##s",
    "dim",
]


def tiny_tokenizer() -> Tokenizer:
    vocab = {token: index for index, token in enumerate(TINY_VOCAB)}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    return tokenizer


@pytest.fixture
def tiny_model(tmp_path: Path) -> Path:
    folder = tmp_path / "tiny"
    folder.mkdir()
    tiny_tokenizer().save(str(folder / "tokenizer.json"))
    table = np.array(
        [[i, 1, -i, 0.5] for i in range(len(TINY_VOCAB))], dtype=np.float32
    )
    table[0] = 0
    save_file({"embeddings": table}, folder / "model.safetensors")
    return folder
