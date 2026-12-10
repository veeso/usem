# µSEM development workspace

µSEM is a family of static embedding models for microcontrollers. This
workspace holds the family specification, agent instructions, development
skills and pinned references to the individual model repositories.
Each model lives on Hugging Face and appears here as a Git submodule.

Start with the [family specification](uSEM.md) and [agent guide](AGENTS.md).
The [esp-agent family tracker](https://github.com/veeso/esp-agent/issues/111)
records research decisions, evidence and the next experiment.

## Hugging Face model registry

The registry is empty. Add the first row when a model is registered as a
submodule. Each revision links to the exact commit on Hugging Face.

| Model on Hugging Face | Parameters | Language | Submodule | Pinned revision | Model license |
| --------------------- | ---------: | -------- | --------- | --------------- | ------------- |

## Checkout

Clone the workspace next to your `esp-agent` checkout. To fetch a particular
model once its submodule has been registered, run
`git submodule update --init -- <model-directory>` from the workspace root.

## License

This workspace uses the [Apache License 2.0](LICENSE). Each model's license
is listed in the registry and in its Hugging Face model card.
