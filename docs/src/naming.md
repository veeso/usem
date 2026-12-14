# Model and dataset names

Every µSEM model release has two spellings of one name. Use the official name for
people and the repository name for machines.

| Where                                                     | Form                     | Example        |
| --------------------------------------------------------- | ------------------------ | -------------- |
| Documents, titles and tables                              | `µSEM-<SIZE>-<language>` | `µSEM-500K-en` |
| Hugging Face, `models/` folders, catalog entries and code | `usem-<size>-<language>` | `usem-500k-en` |

The official name spells µSEM with `µ` (U+00B5), writes the size in uppercase
and the language in lowercase. The repository name is lowercase ASCII.

## Size

The size is the rounded number of learned weights, never a number of bytes.
`500K` means 512,000 weights and `1M` means 1,024,000. µSEM-500K-en is a
666,252-byte file, because the file also holds the scales and the header.

`µSEM-500K` without a language names the size across all languages.

For `multilingual`, the size names the editions whose vocabularies were
combined, not the weights. µSEM-500K-multilingual holds 1,709,696 weights and
µSEM-1M-multilingual holds 2,781,184. Every card and table states the real
count.

## Language

The language is the ISO 639-1 code. It is always written, English included.
`zh` is Simplified Chinese.
`multilingual` is the one model that serves all six languages.

The names that exist or are planned are:

- `µSEM-500K-en`, `µSEM-500K-it`, `µSEM-500K-fr`, `µSEM-500K-de`,
  `µSEM-500K-zh` and `µSEM-500K-es`.
- `µSEM-1M-en`, `µSEM-1M-it`, `µSEM-1M-fr`, `µSEM-1M-de`, `µSEM-1M-zh` and
  `µSEM-1M-es`.
- `µSEM-500K-multilingual` and `µSEM-1M-multilingual`.

Only the models on the [release page](models.md) exist.

## What is not in a model name

The shape, the precision and the version are not in the name. The model README
states them.

## Versions

A version is a Hugging Face tag: `v1`, `v2`. Publish a new tag whenever the
vectors or the tokenizer change, because stored indexes and prototypes must be
rebuilt. A README fix needs no tag. Firmware pins the commit, not the tag.

## Datasets

A release dataset also has two spellings of one name:

| Where                                   | Form                     | Example          |
| --------------------------------------- | ------------------------ | ---------------- |
| Documents, titles and tables            | `µSEM-Corpus-<language>` | `µSEM-Corpus-en` |
| Hugging Face, `datasets/` folders, code | `usem-corpus-<language>` | `usem-corpus-en` |

- **One dataset per language.** It holds the commands, the negatives, the manual
  passages and the queries that the models of that language use. The language
  codes are those of the models, and `multilingual` is the dataset of the shared
  model.
- **No splits in the name.** `train`, `validation` and `test` are parts of one
  dataset, described in its card. The size and the version are not in the name
  either.
- **Versions are tags.** Publish a new tag, `v1`, `v2`, whenever a record, a
  label or a split changes, because scores on different versions cannot be
  compared. A card fix needs no tag. Models pin the commit, not the tag.

## Research artifacts

Research models and datasets are named `usem-lab-<subject>`. They are never a
release, and a released model never names a research dataset as its data.
