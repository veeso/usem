"""The 16,000-entry WordPiece vocabulary tailored to embedded work."""

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from tokenizers import models

from usem_embedded.embed import StaticTable
from usem_embedded.export import write_json
from usem_embedded.pins import VOCAB_SIZE

SPECIALS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
NEW_WORD_MIN_COUNT = 20
MAX_NEW_WORDS = 1_000
MIN_CHAR_COUNT = 5
ASCII = tuple(chr(code) for code in range(33, 127))


@dataclass(frozen=True)
class VocabPlan:
    """`tokens[i]` has new id `i` and came from Potion id `source_ids[i]`, if any.

    `ranks[i]` is its position by share of the embedded text, 0 being the most used.
    """

    tokens: tuple[str, ...]
    source_ids: tuple[int | None, ...]
    ranks: tuple[int, ...]
    stats: dict


def word_counts(model: StaticTable, texts: Iterable[str]) -> Counter:
    """Counts the words of `texts` as the tokenizer of `model` splits them."""
    normalizer = model.tokenizer.normalizer
    splitter = model.tokenizer.pre_tokenizer
    counts: Counter = Counter()
    for text in texts:
        pieces = splitter.pre_tokenize_str(normalizer.normalize_str(text))
        counts.update(word for word, _ in pieces)
    return counts


def english_piece(token: str, alphabet: frozenset[str]) -> bool:
    """True when every character of the piece, without its `##`, is in `alphabet`."""
    body = token[2:] if token.startswith("##") and len(token) > 2 else token
    return all(character in alphabet for character in body)


def _wordpiece(tokens: Iterable[str]) -> models.WordPiece:
    vocab = {token: index for index, token in enumerate(tokens)}
    return models.WordPiece(vocab, unk_token="[UNK]", max_input_chars_per_word=100)


class Pieces:
    """Tokenizes words with one vocabulary, once per word."""

    def __init__(self, model: models.WordPiece):
        self.model = model
        self.cache: dict[str, tuple[str, ...]] = {}

    def __call__(self, word: str) -> tuple[str, ...]:
        if word not in self.cache:
            self.cache[word] = tuple(t.value for t in self.model.tokenize(word))
        return self.cache[word]


def _shares(sectors: Mapping[str, Counter], pieces: Pieces) -> Counter:
    """Each sector's token counts sum to 1; the sectors are then averaged."""
    shares: Counter = Counter()
    for words in sectors.values():
        counts: Counter = Counter()
        for word, count in words.items():
            for piece in pieces(word):
                counts[piece] += count
        total = sum(counts.values())
        for token, count in counts.items():
            # A Counter holds floats here, which its type stubs do not allow.
            shares[token] += count / total / len(sectors)  # ty: ignore[invalid-assignment]
    return shares


def _affinity(
    potion: StaticTable, ids: dict[str, int], shares: Counter
) -> dict[str, float]:
    """Cosine of every Potion row to the share-weighted centroid of the embedded text."""
    norms = np.linalg.norm(potion.table, axis=1, keepdims=True)
    rows = potion.table / np.where(norms == 0, 1, norms)
    centroid = sum(
        (share * rows[ids[t]] for t, share in shares.items() if share and t != "[UNK]"),
        np.zeros(rows.shape[1]),
    )
    similarities = rows @ centroid / (np.linalg.norm(centroid) or 1)
    return {token: float(similarities[index]) for token, index in ids.items()}


def coverage(words: Counter, pieces: Callable[[str], tuple[str, ...]]) -> dict:
    total_words = sum(words.values())
    total = unknown = 0
    for word, count in words.items():
        total += len(pieces(word)) * count
        unknown += pieces(word).count("[UNK]") * count
    return {
        "words": total_words,
        "pieces_per_word": round(total / total_words, 4),
        "unk_rate": round(unknown / total, 6),
    }


def build_vocab(
    potion: StaticTable,
    domain_texts: Mapping[str, Iterable[str]],
    size: int = VOCAB_SIZE,
    report_texts: Mapping[str, Iterable[str]] | None = None,
    english_filler: bool = False,
) -> VocabPlan:
    """Selects the vocabulary from embedded training text only.

    `report_texts` are measured in `stats` and never rank a token. With
    `english_filler`, a token that the training text never uses is only a candidate
    when English text can produce it: its characters are in the kept alphabet.
    """
    potion_ids = potion.tokenizer.get_vocab()
    potion_pieces = Pieces(potion.tokenizer.model)
    sectors = {
        name: word_counts(potion, texts) for name, texts in sorted(domain_texts.items())
    }
    domain: Counter = sum(sectors.values(), Counter())

    characters: Counter = Counter()
    for word, count in domain.items():
        for character in word:
            characters[character] += count
    wanted = frozenset(ASCII) | {
        c for c, n in characters.items() if n >= MIN_CHAR_COUNT
    }
    mandatory = {
        token
        for c in wanted
        if c in potion_ids
        for token in (c, f"##{c}")
        if token in potion_ids
    }

    new_words = [
        word
        for word, count in sorted(domain.items(), key=lambda item: (-item[1], item[0]))
        if count >= NEW_WORD_MIN_COUNT and len(potion_pieces(word)) >= 2
    ][:MAX_NEW_WORDS]

    shares = _shares(sectors, potion_pieces)
    affinity = _affinity(potion, potion_ids, shares)
    # Most Potion tokens never occur in embedded text. Filling those slots by spelling
    # would keep any word of the early letters, so they go by closeness of meaning.
    ranked = sorted(
        (
            t
            for t in potion_ids
            if t not in mandatory
            and t not in SPECIALS
            and (not english_filler or shares[t] or english_piece(t, wanted))
        ),
        key=lambda token: (
            -shares[token],
            0 if shares[token] else -affinity[token],
            token,
        ),
    )
    room = size - len(SPECIALS) - len(mandatory) - len(new_words)
    if not 0 <= room <= len(ranked):
        raise ValueError(f"cannot fill a vocabulary of {size} tokens")
    chosen = ranked[:room]

    # Refine once: the new words make some counted pieces redundant, so their slots go
    # to the next ranked tokens. Fills that were never counted stay where they are.
    draft = Pieces(_wordpiece([*SPECIALS, *mandatory, *chosen, *new_words]))
    used = set(_shares(sectors, draft))
    redundant = [token for token in chosen if shares[token] and token not in used]
    replacements = ranked[room : room + len(redundant)]
    kept = [
        token for token in chosen if token not in set(redundant[: len(replacements)])
    ]
    kept += replacements

    from_potion = sorted({*mandatory, *kept}, key=potion_ids.__getitem__)
    tokens = (*SPECIALS, *from_potion, *sorted(new_words))
    final = Pieces(_wordpiece(tokens))
    final_shares = _shares(sectors, final)
    order = sorted(
        range(len(tokens)), key=lambda i: (-final_shares[tokens[i]], tokens[i])
    )
    ranks = [0] * len(tokens)
    for rank, index in enumerate(order):
        ranks[index] = rank

    reported = {
        name: word_counts(potion, texts) for name, texts in (report_texts or {}).items()
    }
    reported = {"train": domain} | reported
    stats: dict = {
        name: {
            "before": coverage(words, potion_pieces),
            "after": coverage(words, final),
        }
        for name, words in reported.items()
    }
    selected = set(tokens)
    everywhere: Counter = sum(reported.values(), Counter())
    stats["kept"] = len(selected & set(potion_ids))
    stats["new"] = len(new_words)
    stats["dropped"] = len(set(potion_ids) - selected)
    stats["mandatory"] = len(mandatory) + len(SPECIALS)
    stats["used_in_train"] = sum(final_shares[token] > 0 for token in tokens)
    stats["filler"] = sum(
        not final_shares[token] and token not in mandatory and token not in SPECIALS
        for token in tokens
    )
    stats["alphabet"] = "".join(sorted(wanted))
    stats["dropped_words"] = [
        word
        for word, _ in sorted(everywhere.items(), key=lambda item: (-item[1], item[0]))
        if word in potion_ids and word not in selected
    ][:50]
    return VocabPlan(
        tokens=tokens,
        source_ids=tuple(potion_ids.get(token) for token in tokens),
        ranks=tuple(ranks),
        stats=stats,
    )


def write_tokenizer(plan: VocabPlan, potion_tokenizer_json: Path, out: Path) -> None:
    """Copies Potion's `tokenizer.json` with the new vocabulary and special token ids."""
    data = json.loads(potion_tokenizer_json.read_text(encoding="utf-8"))
    ids = {token: index for index, token in enumerate(plan.tokens)}
    data["model"]["type"] = "WordPiece"
    data["model"]["vocab"] = ids
    data["added_tokens"] = [
        entry | {"id": ids[entry["content"]]} for entry in data["added_tokens"]
    ]
    for token, entry in data["post_processor"]["special_tokens"].items():
        entry["ids"] = [ids[token]]
    write_json(out, data)


def write_plan(plan: VocabPlan, path: Path) -> None:
    write_json(path, asdict(plan))


def read_plan(path: Path) -> VocabPlan:
    data = json.loads(path.read_text(encoding="utf-8"))
    return VocabPlan(
        tokens=tuple(data["tokens"]),
        source_ids=tuple(data["source_ids"]),
        ranks=tuple(data["ranks"]),
        stats=data["stats"],
    )
