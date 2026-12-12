# µSEM model collection

![logo](./docs/src/logotype-200.png)

µSEM (pronounced microsem) is a family of static embedding models for
microcontrollers. This repository collects the models by parameter count and
language, with the datasets they are made from. Each model and dataset lives on
Hugging Face and appears here as a Git submodule pinned to a specific revision.

The [family specification](docs/src/specification.md) describes the 500K
and 1M targets. The documentation, the release models and the experiment
reports are published at <https://usem.veeso.dev>.
The [esp-agent family tracker](https://github.com/veeso/esp-agent/issues/111)
records research decisions, evidence and the next experiment.

## Hugging Face model registry

Each revision links to the exact commit on Hugging Face.

### Release models

Releases are the supported µSEM editions, kept under `models/`.
Pick µSEM-500K-en when the model must fit in about 700 KB of flash, and
µSEM-1M-en when you can spare 1.3 MB for higher scores. The
[release models page](https://usem.veeso.dev/models.html) compares them.

<!-- markdownlint-disable MD013 -->

| Model on Hugging Face                                     | Parameters | Language | Submodule                                  | Pinned revision                                                                                        | Model license |
| --------------------------------------------------------- | ---------: | -------- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------ | ------------- |
| [µSEM-500K-en](https://huggingface.co/veeso/usem-500k-en) |    512,000 | English  | [models/usem-500k-en](models/usem-500k-en) | [`340146f`](https://huggingface.co/veeso/usem-500k-en/commit/340146fd9be3bc1a97259cf9d8daaa8ef3c70d73) | MIT           |
| [µSEM-1M-en](https://huggingface.co/veeso/usem-1m-en)     |  1,024,000 | English  | [models/usem-1m-en](models/usem-1m-en)     | [`4f355e3`](https://huggingface.co/veeso/usem-1m-en/commit/4f355e3469b5578a8e7e2cb7b33680bce4a512c5)   | MIT           |

<!-- markdownlint-enable MD013 -->

### Release datasets

Release datasets hold the data that release models are made from and scored on.
They are kept under `datasets/`. A model can be released only with a release
dataset.

<!-- markdownlint-disable MD013 -->

| Dataset on Hugging Face                                                | Records | Language | Submodule                                          | Pinned revision                                                                                                   | Dataset license  |
| ---------------------------------------------------------------------- | ------: | -------- | -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | ---------------- |
| [µSEM-Corpus-en](https://huggingface.co/datasets/veeso/usem-corpus-en) |  27,240 | English  | [datasets/usem-corpus-en](datasets/usem-corpus-en) | [`443c3f8`](https://huggingface.co/datasets/veeso/usem-corpus-en/commit/443c3f8499c4aa95400f0bb449a14103ffb9d14c) | other (see card) |

<!-- markdownlint-enable MD013 -->

### Experimental models

µSEM Lab artifacts answer a research question and are kept under
`experiments/`. They are never releases.

<!-- markdownlint-disable MD013 -->

| Model on Hugging Face                                                                                     |           Parameters | Language | Submodule                                                                                            | Pinned revision                                                                                                                | Model license |
| --------------------------------------------------------------------------------------------------------- | -------------------: | -------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------- |
| [usem-lab-potion-2m-embedded-en](https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en)             |            1,024,000 | English  | [experiments/usem-lab-potion-2m-embedded-en](experiments/usem-lab-potion-2m-embedded-en)             | [`24153ed`](https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/commit/24153ed1a280396342271b3163d1174b1764e4cb)       | MIT           |
| [usem-lab-embedded-en-precision-width](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width) | 256,000 to 1,024,000 | English  | [experiments/usem-lab-embedded-en-precision-width](experiments/usem-lab-embedded-en-precision-width) | [`e50b85c`](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width/commit/e50b85c7e3656999e273310fa2be88d66275969d) | MIT           |
| [usem-lab-embedded-en-vocab-size](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size)           | 256,000 to 1,024,000 | English  | [experiments/usem-lab-embedded-en-vocab-size](experiments/usem-lab-embedded-en-vocab-size)           | [`f24c263`](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size/commit/f24c263160b81a381b96a346963cc44fcc8296b3)      | MIT           |
| [usem-lab-embedded-en-4k-retrain](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain)           |   256,000 to 512,000 | English  | [experiments/usem-lab-embedded-en-4k-retrain](experiments/usem-lab-embedded-en-4k-retrain)           | [`787550e`](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain/commit/787550e45fc8a3fb366f7b81d21ba9bc88840f9e)      | MIT           |
| [usem-lab-embedded-en-shapes](https://huggingface.co/veeso/usem-lab-embedded-en-shapes)                   | 512,000 to 1,024,000 | English  | [experiments/usem-lab-embedded-en-shapes](experiments/usem-lab-embedded-en-shapes)                   | [`7bb847d`](https://huggingface.co/veeso/usem-lab-embedded-en-shapes/commit/7bb847decfa583b7de50c1f84e5b82ce253d1f14)          | MIT           |

<!-- markdownlint-enable MD013 -->

## Checkout

Clone the workspace next to your `esp-agent` checkout. To fetch a particular
model once its submodule has been registered, run
`git submodule update --init -- <model-directory>` from the workspace root.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) to set up the tools and run the checks.

## License

This workspace uses the [Apache License 2.0](LICENSE). Each model's license
is listed in the registry and in its Hugging Face model card.
