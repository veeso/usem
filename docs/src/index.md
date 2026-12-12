# µSEM — Micro Static Embedding Models

![µSEM logotype](logotype-200.png)

µSEM (pronounced microsem) is a family of static embedding models for
microcontrollers. A firmware author reserves a known amount of flash for
language support and still matches a paraphrased command or finds the right
passage in a manual.

If you're new to embeddings, start with [From text to µSEM](getting-started.md).

The family targets µSEM-500K and µSEM-1M. The goal is for each
packed model to stay under 1 MB (1.5 MB for µSEM-1M) and keep more than 95% of the pinned
`potion-base-2M` score on both command routing and manual retrieval. esp-agent
runs them.

Read the [family specification](specification.md), the
[release models](models.md) and the [experiment reports](experiments/index.md).
The code lives in the [GitHub repository](https://github.com/veeso/usem), and
the [esp-agent family tracker](https://github.com/veeso/esp-agent/issues/111)
records research decisions, evidence and the next experiment.

## Release models

Pick µSEM-500K-en when the model must fit in about 700 KB of flash, and
µSEM-1M-en when you can spare 1.3 MB for higher scores. The
[release models page](models.md) compares them.

<!-- markdownlint-disable MD013 -->

| Model on Hugging Face                                     | Parameters | Language | Pinned revision                                                                                        | Model license |
| --------------------------------------------------------- | ---------: | -------- | ------------------------------------------------------------------------------------------------------ | ------------- |
| [µSEM-500K-en](https://huggingface.co/veeso/usem-500k-en) |    512,000 | English  | [`340146f`](https://huggingface.co/veeso/usem-500k-en/commit/340146fd9be3bc1a97259cf9d8daaa8ef3c70d73) | MIT           |
| [µSEM-1M-en](https://huggingface.co/veeso/usem-1m-en)     |  1,024,000 | English  | [`4f355e3`](https://huggingface.co/veeso/usem-1m-en/commit/4f355e3469b5578a8e7e2cb7b33680bce4a512c5)   | MIT           |

<!-- markdownlint-enable MD013 -->

## Release datasets

Release datasets hold the data that release models are made from and scored on.
They are kept under `datasets/` in the repository. A model can be released only
with a release dataset.

<!-- markdownlint-disable MD013 -->

| Dataset on Hugging Face                                                | Records | Language | Pinned revision                                                                                                   | Dataset license  |
| ---------------------------------------------------------------------- | ------: | -------- | ----------------------------------------------------------------------------------------------------------------- | ---------------- |
| [µSEM-Corpus-en](https://huggingface.co/datasets/veeso/usem-corpus-en) |  27,240 | English  | [`443c3f8`](https://huggingface.co/datasets/veeso/usem-corpus-en/commit/443c3f8499c4aa95400f0bb449a14103ffb9d14c) | other (see card) |

<!-- markdownlint-enable MD013 -->

## Experimental models

µSEM Lab artifacts answer a research question and are never releases. Each
one comes from an [experiment report](experiments/index.md).

<!-- markdownlint-disable MD013 -->

| Model on Hugging Face                                                                                     |           Parameters | Language | Pinned revision                                                                                                                | Model license |
| --------------------------------------------------------------------------------------------------------- | -------------------: | -------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------- |
| [usem-lab-potion-2m-embedded-en](https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en)             |            1,024,000 | English  | [`24153ed`](https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/commit/24153ed1a280396342271b3163d1174b1764e4cb)       | MIT           |
| [usem-lab-embedded-en-precision-width](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width) | 256,000 to 1,024,000 | English  | [`e50b85c`](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width/commit/e50b85c7e3656999e273310fa2be88d66275969d) | MIT           |
| [usem-lab-embedded-en-vocab-size](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size)           | 256,000 to 1,024,000 | English  | [`f24c263`](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size/commit/f24c263160b81a381b96a346963cc44fcc8296b3)      | MIT           |
| [usem-lab-embedded-en-4k-retrain](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain)           |   256,000 to 512,000 | English  | [`787550e`](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain/commit/787550e45fc8a3fb366f7b81d21ba9bc88840f9e)      | MIT           |
| [usem-lab-embedded-en-shapes](https://huggingface.co/veeso/usem-lab-embedded-en-shapes)                   | 512,000 to 1,024,000 | English  | [`7bb847d`](https://huggingface.co/veeso/usem-lab-embedded-en-shapes/commit/7bb847decfa583b7de50c1f84e5b82ce253d1f14)          | MIT           |

<!-- markdownlint-enable MD013 -->
