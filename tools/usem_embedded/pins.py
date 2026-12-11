"""Pinned revisions, checksums, seeds and policy of the embedded English experiment."""

POTION_REPO = "minishlab/potion-base-2M"
POTION_REVISION = "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"
POTION_MODEL_SHA256 = "f95ffde02ad06f63ae38eb9d400038cd5ccaf8411ec3cb650c6025113f96cbb8"
POTION_TOKENIZER_SHA256 = (
    "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50"
)

# Shape of the candidate: the µSEM-1M shape of docs/src/specification.md.
VOCAB_SIZE = 16_000
DIM = 64
MAX_TOKENS = 512

TRAIN_SEED = 42
SPLIT_SALT = "usem-0.8-en-v1"
SAMPLE_SEED = 20261211

# The grouped 0.8 split.
SPLIT_REPO = "veeso/usem-lab-en-splits"
SPLIT_REVISION = "fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd"

# esp-agent's `MatchPolicy::DEFAULT`.
MIN_SIMILARITY = 0.20
MIN_MARGIN = 0.15
MIN_KNOWN_TOKEN_RATIO = 0.5

TEACHER_REPO = "BAAI/bge-base-en-v1.5"
TEACHER_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"

# The #88 reference model that #84 shrinks: a folder of its Lab repository.
REFERENCE_REPO = "veeso/usem-lab-potion-2m-embedded-en"
REFERENCE_FOLDER = "c3-embedded-adapted"
REFERENCE_REVISION = "24153ed1a280396342271b3163d1174b1764e4cb"
REFERENCE_SHA256 = {
    "model.safetensors": (
        "6b4ff8a08a4b6d82afc1e641fe4efe0e3f8f478fb69875be49cd60dfe383b383"
    ),
    "tokenizer.json": (
        "eb2851b9eb7b73b2194d5bc2866762a2d8d8b1c745491c5d870cd92b4e5d083c"
    ),
    "model.bin": "29573168b9a88b69e73caf58360f23290bf9ca00331af5bc88c45b7218ff555e",
}

# esp-agent `main`, whose `esp-agent-pack` writes every packed image of #86:
# `feat(model)!: load and pool f16 and int8 embedding tables`.
PACKER_REPO = "veeso/esp-agent"
PACKER_REVISION = "8751e222e8eded566dcaddad3de1f202eeb8cd72"
