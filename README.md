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
| [µSEM-500K-en](https://huggingface.co/veeso/usem-500k-en) |    512,000 | English  | [models/usem-500k-en](models/usem-500k-en) | [`a4fac87`](https://huggingface.co/veeso/usem-500k-en/commit/a4fac871bc44ea8924651e575a352d17c3a3dd61) | MIT           |
| [µSEM-1M-en](https://huggingface.co/veeso/usem-1m-en)     |  1,024,000 | English  | [models/usem-1m-en](models/usem-1m-en)     | [`870bce0`](https://huggingface.co/veeso/usem-1m-en/commit/870bce0e392e88986eb7989dac07f8559f63d75d)   | MIT           |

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
| [usem-lab-embedded-en-precision-width](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width) | 256,000 to 1,024,000 | English  | [experiments/usem-lab-embedded-en-precision-width](experiments/usem-lab-embedded-en-precision-width) | [`5fc3458`](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width/commit/5fc34580094be7c7b2da6e43f489a884649d4e46) | MIT           |
| [usem-lab-embedded-en-vocab-size](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size)           | 256,000 to 1,024,000 | English  | [experiments/usem-lab-embedded-en-vocab-size](experiments/usem-lab-embedded-en-vocab-size)           | [`b9d9351`](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size/commit/b9d9351b6186e4a582987ccdb2e5b6f9d83c2967)      | MIT           |
| [usem-lab-embedded-en-4k-retrain](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain)           |   256,000 to 512,000 | English  | [experiments/usem-lab-embedded-en-4k-retrain](experiments/usem-lab-embedded-en-4k-retrain)           | [`713eb55`](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain/commit/713eb55dc673f71886d91442bda8835435b45608)      | MIT           |
| [usem-lab-embedded-en-shapes](https://huggingface.co/veeso/usem-lab-embedded-en-shapes)                   | 512,000 to 1,024,000 | English  | [experiments/usem-lab-embedded-en-shapes](experiments/usem-lab-embedded-en-shapes)                   | [`081bc1e`](https://huggingface.co/veeso/usem-lab-embedded-en-shapes/commit/081bc1e2d3df404dd15a0fa9d7dee2db6dc0afaf)          | MIT           |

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
