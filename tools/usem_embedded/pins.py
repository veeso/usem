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

# The release dataset, tag `v1`. Lab recipes pin `fe1cb89`, with the same data files.
SPLIT_REPO = "veeso/usem-corpus-en"
SPLIT_REVISION = "443c3f8499c4aa95400f0bb449a14103ffb9d14c"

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

# esp-agent `main`, whose `esp-agent-pack` writes every packed image as version 3:
# `feat(model)!: fingerprint models and refuse prototypes of another model`.
PACKER_REPO = "veeso/esp-agent"
PACKER_REVISION = "577171a57bcde60c40228ac17c1ec14d73007c4b"

# The #86 vocabulary-size Lab model whose `v4k-f32` and `v8k-f32` rows #117 retrains.
VOCAB_LAB_REPO = "veeso/usem-lab-embedded-en-vocab-size"
VOCAB_LAB_REVISION = "b9d9351b6186e4a582987ccdb2e5b6f9d83c2967"
VOCAB_LAB_SHA256 = {
    "v16k-f32": {
        "model.safetensors": (
            "0e230923233ca8ac2650136c88558bb81a42cc8fe18b4365b5f4b2b1596b58f8"
        ),
        "tokenizer.json": (
            "6c89a74edc7fa1777ca0f839a9531c6442e1c3a5ebe8080b27b9d49d21f31416"
        ),
        "plan.json": (
            "807b67a419cb5be59b998eb0c9b34199bfc7c83962e1da985dd4d456a934a042"
        ),
    },
    "v4k-f32": {
        "model.safetensors": (
            "fc3cf82382cad3d8bd75bc15fa045ea075efa0f78407b459e37e111182da1c03"
        ),
        "tokenizer.json": (
            "76a1146998de82415464e969397beac699a95f4fc3ed7dff449946fe6d2e4edb"
        ),
        "plan.json": (
            "b98d620cdcddee592bd4c185e36bb6577b679fdfb548f3c0799d1a6cfc8334d6"
        ),
    },
    "v8k-f32": {
        "model.safetensors": (
            "0a26b528da8db4a25663ec277e3d92795baa67d5d0d7b50b740a1a0042051048"
        ),
        "tokenizer.json": (
            "8bfe89452fb3571bb8735c1ea2e211e947aa1908c6d28b348d881998a0da40f6"
        ),
        "plan.json": (
            "300d61b219c10430f9a5f9600f9c570d007e64e7970413375126779eb75eddf7"
        ),
    },
}

# The #87 compact-shapes Lab model whose folders become the first two releases.
SHAPES_LAB_REPO = "veeso/usem-lab-embedded-en-shapes"
SHAPES_LAB_REVISION = "7bb847decfa583b7de50c1f84e5b82ce253d1f14"
SHAPES_LAB_SHA256 = {
    "v8k-d64-copied-start-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "79e843496690c9266f675bdf59809e07b0615fb1fed72c4170a781f52c498312"
        ),
        "packed.bin": (
            "eed5b61a6e93deac013b5e0643e24f7cb08c43f1c31e884acc351134117397d8"
        ),
        "recipe.json": (
            "6973e712b8c53f916e0174e886dca09fa771e877c5932704a04ea6f72b09098d"
        ),
        "reference.json": (
            "d5780f991f3e88955e24235d9cf127b1c8ded258dfbc7b2a836673a9d153fa31"
        ),
        "tokenizer.json": (
            "8bfe89452fb3571bb8735c1ea2e211e947aa1908c6d28b348d881998a0da40f6"
        ),
    },
    "v16k-d64-copied-start-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "dc4dfcabc402d0170af9f3bee66481e0c39543f922626e96be6f90d57b4bb767"
        ),
        "packed.bin": (
            "d5b7672879954582dbf9fd99132f9fd1cfb14654b3c5c0361935595f505c71fc"
        ),
        "recipe.json": (
            "da1a1a15ced591d8b5536845bf3bc15135b3e651647c0fc3eb00c5ecefcebe18"
        ),
        "reference.json": (
            "cdb642373f855fdcb0c97c7717a14dbf49a4a19fabcacabce1388dcb1c6e89fe"
        ),
        "tokenizer.json": (
            "6c89a74edc7fa1777ca0f839a9531c6442e1c3a5ebe8080b27b9d49d21f31416"
        ),
    },
}
