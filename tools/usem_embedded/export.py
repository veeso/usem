"""Model folders and the reference fixtures that Rust inference is checked against."""

import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from usem_embedded.embed import StaticTable, embed, encode_ids, load_model, sha256_file

# The frozen esp-agent baseline as merged by veeso/esp-agent#112: `CORPUS` of
# `examples/common/src/corpus.rs`, then the search queries and turn lines of
# `examples/common/src/baseline.rs`. Training data never holds any of them.
BASELINE_TEXTS: tuple[str, ...] = (
    "The pump motor stops when the bearing temperature exceeds 90 degrees Celsius.",
    "Replace the pump bearing when vibration rises above 7 millimeters per second.",
    "The thermostat lowers the heating to 17 degrees at night.",
    "Connect the display data line to GPIO 21 and the clock line to GPIO 22.",
    "Enter the Wi-Fi network name and password in the provisioning menu.",
    "After an emergency stop, the robot arm returns slowly to its home position.",
    "A watchdog reset in the log means the main task stopped responding.",
    "After a crash, the firmware saves a core dump to flash for later analysis.",
    "Why does the motor shut down when it gets hot?",
    "When should I change the bearing?",
    "How warm is the house kept at night?",
    "Which pins does the screen use?",
    "Where do I type the Wi-Fi password?",
    "What does the arm do after an emergency stop?",
    "What does a watchdog reset mean?",
    "",
    "ᚠᚢᚦ ᚨᚱᚲ",
    "best chocolate cake recipe",
    "pump bearing",
    "find out why the device crashed",
    "tuna on the desk lamp",
    "put the desk lamp on",
    "trun off the flor lamp",
    "dim the desk lamb to 30%",
    "set the floor lamp to 40 percent",
    "Turn on the living room lights",
    "Turn on the lamb",
    "turn of the desk lamp",
    "Dim the lamp to 37%",
    "The desk one",
    "what is the weather",
    "turn on the attic lamp",
    "dim desk lamp to 150%",
)

# The baseline plus inputs where a Python and a Rust tokenizer could disagree.
FIXTURE_TEXTS: tuple[str, ...] = BASELINE_TEXTS + (
    "",
    "ᚠᚢᚦ ᚨᚱᚲ",
    "Héllo WÖRLD, Ça va?",
    "中文 GPIO",
    "set gpio12 to high!!!",
    "a" * 101,
    "configure the mqtt broker " * 130,
    "Modbus RTU 9600-8N1 on UART2",
)


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_reference(
    model: StaticTable, path: Path, texts: Sequence[str] = FIXTURE_TEXTS
) -> None:
    """Writes the token ids and vector of every fixture text."""
    vectors = embed(model, texts)
    entries = [
        {
            "text": text,
            "ids_with_unk": encode_ids(model, text, keep_unk=True),
            "vector": [float(f"{value:.9g}") for value in vector],
        }
        for text, vector in zip(texts, vectors, strict=True)
    ]
    write_json(path, {"texts": entries})


def export_model(
    tokenizer_json: Path,
    rows: np.ndarray,
    recipe: dict,
    out: Path,
    texts: Sequence[str] = FIXTURE_TEXTS,
) -> dict[str, str]:
    """Writes one esp-agent model folder and returns the SHA-256 of every file."""
    out.mkdir(parents=True, exist_ok=True)
    save_file({"embeddings": rows.astype(np.float32)}, out / "model.safetensors")
    shutil.copyfile(tokenizer_json, out / "tokenizer.json")
    write_json(out / "config.json", {"normalize": True})
    write_json(out / "recipe.json", recipe)
    write_reference(load_model(out), out / "reference.json", texts)
    names = (
        "config.json",
        "model.safetensors",
        "recipe.json",
        "reference.json",
        "tokenizer.json",
    )
    return {name: sha256_file(out / name) for name in names}
