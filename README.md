# µSEM model collection

![logo](./docs/src/logotype-200.png)

µSEM (pronounced microsem) is a family of static embedding models for
microcontrollers. This repository collects the models by parameter count and
language. Each model lives on Hugging Face and appears here as a Git submodule
pinned to a specific revision.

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
| [µSEM-500K-en](https://huggingface.co/veeso/usem-500k-en) |    512,000 | English  | [models/usem-500k-en](models/usem-500k-en) | [`9f24433`](https://huggingface.co/veeso/usem-500k-en/commit/9f244336ad4afca03670eed4240cb1260a53e46c) | MIT           |
| [µSEM-1M-en](https://huggingface.co/veeso/usem-1m-en)     |  1,024,000 | English  | [models/usem-1m-en](models/usem-1m-en)     | [`c6a06b2`](https://huggingface.co/veeso/usem-1m-en/commit/c6a06b2964178ca0300ff1d369889454f294f26c)   | MIT           |

<!-- markdownlint-enable MD013 -->

### Experimental models

µSEM Lab artifacts answer a research question and are kept under
`experiments/`. They include datasets and are never releases.

<!-- markdownlint-disable MD013 -->

| Model on Hugging Face                                                                                     |           Parameters | Language | Submodule                                                                                            | Pinned revision                                                                                                                | Model license    |
| --------------------------------------------------------------------------------------------------------- | -------------------: | -------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ---------------- |
| [usem-lab-en-splits](https://huggingface.co/datasets/veeso/usem-lab-en-splits)                            |              dataset | English  | [experiments/usem-lab-en-splits](experiments/usem-lab-en-splits)                                     | [`fe1cb89`](https://huggingface.co/datasets/veeso/usem-lab-en-splits/commit/fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd)          | other (see card) |
| [usem-lab-potion-2m-embedded-en](https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en)             |            1,024,000 | English  | [experiments/usem-lab-potion-2m-embedded-en](experiments/usem-lab-potion-2m-embedded-en)             | [`24153ed`](https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/commit/24153ed1a280396342271b3163d1174b1764e4cb)       | MIT              |
| [usem-lab-embedded-en-precision-width](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width) | 256,000 to 1,024,000 | English  | [experiments/usem-lab-embedded-en-precision-width](experiments/usem-lab-embedded-en-precision-width) | [`5fc3458`](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width/commit/5fc34580094be7c7b2da6e43f489a884649d4e46) | MIT              |
| [usem-lab-embedded-en-vocab-size](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size)           | 256,000 to 1,024,000 | English  | [experiments/usem-lab-embedded-en-vocab-size](experiments/usem-lab-embedded-en-vocab-size)           | [`b9d9351`](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size/commit/b9d9351b6186e4a582987ccdb2e5b6f9d83c2967)      | MIT              |
| [usem-lab-embedded-en-4k-retrain](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain)           |   256,000 to 512,000 | English  | [experiments/usem-lab-embedded-en-4k-retrain](experiments/usem-lab-embedded-en-4k-retrain)           | [`713eb55`](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain/commit/713eb55dc673f71886d91442bda8835435b45608)      | MIT              |
| [usem-lab-embedded-en-shapes](https://huggingface.co/veeso/usem-lab-embedded-en-shapes)                   | 512,000 to 1,024,000 | English  | [experiments/usem-lab-embedded-en-shapes](experiments/usem-lab-embedded-en-shapes)                   | [`081bc1e`](https://huggingface.co/veeso/usem-lab-embedded-en-shapes/commit/081bc1e2d3df404dd15a0fa9d7dee2db6dc0afaf)          | MIT              |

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
