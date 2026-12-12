# Model names

Every µSEM release has two spellings of one name. Use the official name for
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
666,244-byte file, because the file also holds the scales and the header.

`µSEM-500K` without a language names the size across all languages.

## Language

The language is the ISO 639-1 code. It is always written, English included.
`multilingual` is the one model that serves all six languages.

The names that exist or are planned are:

- `µSEM-500K-en`, `µSEM-500K-it`, `µSEM-500K-fr`, `µSEM-500K-de`,
  `µSEM-500K-zh` and `µSEM-500K-es`.
- `µSEM-1M-en`, `µSEM-1M-it`, `µSEM-1M-fr`, `µSEM-1M-de`, `µSEM-1M-zh` and
  `µSEM-1M-es`.
- `µSEM-1M-multilingual`.

Only the models on the [release page](models.md) exist. The others are names
reserved for later work.

## What is not in the name

The shape, the precision and the version are not in the name. The model README
states them.

## Versions

A version is a Hugging Face tag: `v1`, `v2`. Publish a new tag whenever the
vectors or the tokenizer change, because stored indexes and prototypes must be
rebuilt. A README fix needs no tag. Firmware pins the commit, not the tag.

## Research models

Research models are named `usem-lab-<subject>`. They are never a release.
