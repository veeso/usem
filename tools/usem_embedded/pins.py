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

# The language editions of #110. Pieces come from multilingual BERT, starting rows
# from Potion multilingual, and the alignment target from the English releases.
PIECES_REPO = "google-bert/bert-base-multilingual-uncased"
PIECES_REVISION = "7cbf9a625e29989f6b9c6c2fa68234c304f7e38f"
PIECES_TOKENIZER_SHA256 = (
    "41a9e8ccfd02a7bf5bb8426ed22eec3a5bd81d85d7c10ef4a5cbdbfa21faa21b"
)

MULTILINGUAL_REPO = "minishlab/potion-multilingual-128M"
MULTILINGUAL_REVISION = "73908c3438cf03b6a01bcb9611d62b23d0726f08"
MULTILINGUAL_SHA256 = {
    "model.safetensors": (
        "14b5eb39cb4ce5666da8ad1f3dc6be4346e9b2d601c073302fa0a31bf7943397"
    ),
    "tokenizer.json": (
        "19f1909063da3cfe3bd83a782381f040dccea475f4816de11116444a73e1b6a1"
    ),
}

TRANSLATOR_REPO = "google/madlad400-3b-mt"
TRANSLATOR_REVISION = "fa184c675da0b5c9e1c8694fccd4e12e2d422094"

# Size to the English release, repository and revision, that every edition aligns to
# (1m) or is compared with (both).
ENGLISH_RELEASES = {
    "1m": ("veeso/usem-1m-en", "4f355e3469b5578a8e7e2cb7b33680bce4a512c5"),
    "500k": ("veeso/usem-500k-en", "340146fd9be3bc1a97259cf9d8daaa8ef3c70d73"),
}

# The Lab of the ten language editions and the datasets they were scored on.
EDITION_LAB_REPO = "veeso/usem-lab-language-editions"
EDITION_LAB_REVISION = "322038fc3efe6684dc98fb43b55d5643d801e90b"
EDITION_DATASETS = {
    "it": ("veeso/usem-corpus-it", "27899ca861e6ece19755c3d38782ac394366e410"),
    "fr": ("veeso/usem-corpus-fr", "ce6e2644aa834e2171701168fc75bffc5752e06e"),
    "de": ("veeso/usem-corpus-de", "6c186d49536b6c1967b6be13bafd93f0feecc18d"),
    "zh": ("veeso/usem-corpus-zh", "84c2799c43e523c135af1ea2e8769eeb27ca1cf8"),
    "es": ("veeso/usem-corpus-es", "e7daa785c14f9881f56d3b2aac56ca71a521d371"),
}
EDITION_SCORE_SHA256 = {
    "de-test.json": "6d13434239b2b7fec91852df4711579ecaf22c8516daac5c3da5abe0981a8a00",
    "de-validation.json": "0e8372211fe5286eca7f5d65b26261a0e2658e66c018546f399a4f02f7c2d0d6",
    "es-test.json": "e47f1eff322c7306bc63fa1d43d6f103a075907d670492dcbeda09e3f080d043",
    "es-validation.json": "cd0428afdb30cce667af2088a479189a544ab2599727f41e679df8a15dd17596",
    "fr-test.json": "8e0acca3591948dd1e5a3e6e68167dd8f9902953ed6339a407ed628e3c2d8e1f",
    "fr-validation.json": "bf11b6148ed685a9e57f0a9061c0434645d8d71e74e6c5074f765957507cf520",
    "it-test.json": "a9e37ddf70ea045031c18898d778b3fb57ac8c07dee6cb6753785d06473c4b53",
    "it-validation.json": "94e3e8618f7e98f9faa4378987a8e40912334bd7e19fc3fd0f0c68c243ef25e0",
    "multilingual-test.json": "5166b2d5ae0c8e5a19d5414e4db83c585f1b6fdb196afd455a9eb536d9495537",
    "multilingual-validation.json": "78291297bf9de76bcb30550751e4d219d7b8c8c523b6a26ef49f75ff85aadc27",
    "zh-test.json": "2bac76f729cf853b7f62cd7e4e4d6cd067fe62e0a0e02fd57dc3a5e03e06481f",
    "zh-validation.json": "e1301f08917c4bcfa53aa4bd9529aabcbdaf429a588b2f1af62d01787c5cca8f",
}
EDITION_MANIFEST_SHA256 = {
    "en": "d8955d8011f689ea1bd9e4f093cd6a5fa6a74f8f1f94d6f0a4aa963fac7186ab",
    "de": "1e437554f441483ccfe7ea7c2905599ce36973d7ed64dcac53dc6380179c4f7f",
    "es": "e9d3908b42e5b6d4c3a0a5898e22492546a84f291b67106d39e51c884af178c2",
    "fr": "998347015cc5d10a0336e24fa92905ce95f259b1930503ad077774a38b2d4e1e",
    "it": "d154dccfebc457cc9c179a0d2622b91794233e443389a1bf0e3e7a6f3f38d415",
    "zh": "b76a3fe319eed7a8bf7c24f0a5214c146fb0d28c2b0f8213da00d9ce940e9f24",
}
# The published v1 machine translations predate per-record language tags.
EDITION_MACHINE_SHA256 = {
    "de": "f37bf37f5a1615a0dd3aed9e381d065441f7e9a183374f7e3bb888e46d550cc5",
    "es": "e00673bf997f6cbc0d52f0b9bd942ea314ce27d397cad435d6a726ba39c51862",
    "fr": "6eb8759caea8531e5bb3555ec49dbe5793e07f7ecceb0802da0539a16aa9ca6d",
    "it": "1a89e33c7036fc3c7bb4773eb88c4815992a70c2a82bfb4496b93a84ec7ef651",
    "zh": "91b16ba85bc6b62d674e60506eccc76639c41283c4d59d5fffde4d76a51348f3",
}
# The manifest of `usem-corpus-multilingual`, which pins every file it lists.
CORPUS_MULTILINGUAL_MANIFEST_SHA256 = (
    "e6bc17c3e754466ac69f1f67c81b1c9c6676c85c2d7a1682d95838c5b769fc75"
)
# The English source manifest does not include these published license files.
CORPUS_EN_LICENSE_SHA256 = {
    "Apache-2.0-authored.txt": "d22b873bad954020ea38aec3975d927a2f442ec9d824a279d74c202b15b7e7bc",
    "Apache-2.0-esp-idf.txt": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "Apache-2.0-zephyr.txt": "c6596eb7be8581c18be736c846fb9173b69eccf6ef94c5135893ec56bd92ba08",
    "CC-BY-4.0-massive.txt": "c2e6ea015269147de02117ebdd91f30ef09831251f5345fa8365273b1db1d435",
    "CC-BY-4.0-ros2-documentation.txt": "9e5f1b3c610b9c2da5c313bf81d577a7d1acec686bdb0384edefa6df0f90cd94",
    "CC-BY-SA-4.0-squad.txt": "71bc1e69f0dc969d38f41691ee773fd06ef21c521c16bc568c847d32a70f1035",
    "EPL-2.0-openhab-docs.txt": "fe33d31053be0fbea60137ee7234291049d68c72f4f6880d13c03243c684e0a6",
    "public-domain-doe-handbooks.txt": "cd6ce3d1b625641d1c1adfadb719e6b7808bbeb9a5771f5627b14d97cd156ca0",
}
EDITION_BASELINE_SHA256 = {
    "de": "6d94806c2d33427d6f510173b3ca2bc90f7b25ab9d8abb4355aee11cb7c7cafb",
    "es": "5e29bff21758b9e011167169e7136b321c615bfe44e68c3111fc6bdd7114a405",
    "fr": "9213f86c213952ee2964cea17fb6f87c266b69871b6111280fabdfbcf40079dd",
    "it": "10807fc4a03c70c84a4019a6d0e360102bbc163e3422d7c37dcf9da23c2014c0",
    "zh": "97c055151f2df701635d3ba66afbdc64cefd6a7f284f8ec71f2da692bbe57fec",
}
EDITION_LAB_SHA256 = {
    "de-v16k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "e44539aa926d74e0634cb3d8b396e0b8b1bbb22124ace86480eb6d6b2aeb0a53"
        ),
        "packed.bin": (
            "03c20c724b10167cba1353b3cfe515bd2f04ea41f28ec0d1b7e5a169987042e9"
        ),
        "plan.json": (
            "31fce011f2547028892e234af4cb5d2c844cafce4b740e68f3c3e94fe70cb782"
        ),
        "recipe.json": (
            "49a9361e999f06c4ec82b6485b827fe71bfa97042d4a6a2e25571f79bc754eae"
        ),
        "reference.json": (
            "a9660d060fff8013671dcd43e3069c5bc225e76ac35e91a80297b87f3fa8cf06"
        ),
        "tokenizer.json": (
            "114a7e2f602070de58fe3ba0636dbfb40fd7e94e8ea0a2e45946bd147b712461"
        ),
    },
    "de-v8k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "bf245e1b74bcc7fc383ef4e7de5e073f6ad1ff015d7da3afcb04572a19ce49ff"
        ),
        "packed.bin": (
            "d5721f3d8ac0599f5d2c17a49b791c24806350fd09bc126ffec4046fb09e7db2"
        ),
        "plan.json": (
            "310b6b7e76b0fb4a77cbb48b274df50de82c281686b3b428fc43a9794e81d435"
        ),
        "recipe.json": (
            "d15a9b3be3e9c1a4314c6ffa5577d1b59f60b32e04fcff0cf0f11d9b359d2af4"
        ),
        "reference.json": (
            "d0b45c1643f996bd1bf64cec6b36d4f23c1ed90dbfefa29c4347b876affb28ee"
        ),
        "tokenizer.json": (
            "d5e7d344c80630c95803c216b73e694b903a7a81b6bdeed5d23dbcae25eebe41"
        ),
    },
    "es-v16k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "2b484179cf385acfa30d7804991a3b41c34990ac645ac52d0fb8c8564097f8a1"
        ),
        "packed.bin": (
            "6ee7e115f696fa1e894f12b1a24e20e99e76136bbfd729e772cad89f537e8be9"
        ),
        "plan.json": (
            "027e92ae6361c795b5100e6abdfe6a4d85f4337b6d98738ab25e0c46bbdac0cf"
        ),
        "recipe.json": (
            "57356ce9815ddd8cc3b8b11774b5e47a2c973885c2b2d4ddc1a35b7bc00e376b"
        ),
        "reference.json": (
            "a3f03e8d4d70374d7533f9f9a744caa4346477497e8edcef639d768cac513328"
        ),
        "tokenizer.json": (
            "fff51f59dc093697037dc514b9b463fc272573b30d875e9ca4c94e62e4c55818"
        ),
    },
    "es-v8k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "5e9329ebc33dc4a4011fa2dea128d2c9eec77154e541d7328ff5404ff09e946b"
        ),
        "packed.bin": (
            "aa702e652db69110499271e6206fa1e89e7d1cccd790b9c13598fcda57bc2a9a"
        ),
        "plan.json": (
            "7e824fe79280d44db93a90d84b548da22f8b37fe5447cf7c9934f70367891da9"
        ),
        "recipe.json": (
            "f17a3f9d18966ed7ac0400e13968898db1258251ef4476ef4cd681b53cc49c3a"
        ),
        "reference.json": (
            "343a6b0d5917a2b4d7bff6db6acebce6c7cfd2926e9eb8cddf048cb2b5b4ce87"
        ),
        "tokenizer.json": (
            "fb585dad5806664a8bf3166de6a2f0064c7a5e46bb3bed625d3cfbfafe59ddc2"
        ),
    },
    "fr-v16k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "090bdfb0a2591ddc460e25cee0d7f2ef3168823fc52dde01d8aa8968febe1639"
        ),
        "packed.bin": (
            "7b1a8d5108061c7ccb1626bd77c797a37cae16322b2dad19c2f322e813e93772"
        ),
        "plan.json": (
            "9fd85ad093d7f176072dc681b790bb489e7fa2d5d8141f3a307ded2144ac11a6"
        ),
        "recipe.json": (
            "5f6668befa716abb6ec711f2c27e697a7f4e7d24cb129ce1c5cbc4a80e02c5aa"
        ),
        "reference.json": (
            "a92129ce14fca519847e2da5cd9abf86f80bcc5095b41f8b91d5f6e0aa2167ba"
        ),
        "tokenizer.json": (
            "6179b64ebd0682831e0bf79aefb797e535877f073e1cbbb7c5b6b9af9ba52902"
        ),
    },
    "fr-v8k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "74acb481ca315da79c7072a986c4972ccdc00f476a222d68bfb1cd2f63874f35"
        ),
        "packed.bin": (
            "a662f0e2a9ebe7de72d9781c6e75d951eee63249ff8b6f018d29cd85e446091f"
        ),
        "plan.json": (
            "e0632b16823fa8e7f6ab01d5a7860ac72b389006bf18fea4ddfc5d12f21f482a"
        ),
        "recipe.json": (
            "d2222be16122626d76969bfbdca85318b28a1db8d968b328071c2163e65fd661"
        ),
        "reference.json": (
            "155b1e7ec9b44ea10fe248c5ee509194c5fc68abd9cf508056f50f0157ae008b"
        ),
        "tokenizer.json": (
            "cfa16e3b4279cb13cbc58243e6b0137188b2bf9f2eadbfddce938f0ce0ae0acc"
        ),
    },
    "it-v16k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "9608654e1a241279409d7336cf01088e5ea08e52408249ba7b66243395c1bc1e"
        ),
        "packed.bin": (
            "6a22c436ce595057a080195a7ff09ec34519520af030c6c9b5a657c3d470b162"
        ),
        "plan.json": (
            "93aabd8a33d51029257ccb520d93d3738cd8b2c8f875cdb41c8bb26df394da05"
        ),
        "recipe.json": (
            "bdaac29f1058e4c1d4dc4a300228ec8748fca81bc7e57c1c0904b6529879506f"
        ),
        "reference.json": (
            "83b5eca0e264892df135475b2b716ee6e4b5d8d7a79986e0ba2bcc78dba3e60a"
        ),
        "tokenizer.json": (
            "b127f4d3ba1ec08f81af44721fe5770338de9e42a314108777717aa71e7cf4c5"
        ),
    },
    "it-v8k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "8d633249ab2b32306ccde387dec97bb580a99220c19987bfd95eec0ff29204a4"
        ),
        "packed.bin": (
            "63a87d6795eb5871df86293f70d70396e862923af5f33637caf5d27f48c9abf7"
        ),
        "plan.json": (
            "1216bea11c2d43bd28d7c209ead3fb694258ff6f8b4a491d1f448768b8982778"
        ),
        "recipe.json": (
            "109531b69572d5a84ddffe08aaf9e3561a055a96b3cc919e91590499d0c04f5a"
        ),
        "reference.json": (
            "a33df1989438fb0e305f111b742e0bb17d81513376854f90702c92750dd47273"
        ),
        "tokenizer.json": (
            "7d5850550ee2082ecf6ed18f0c1217424aa80c1ef3eb0a684c5409127b314b13"
        ),
    },
    "zh-v16k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "453a290957a3397f407d1760acba12c3e7e6a413b652fd98c9528e591faceb9f"
        ),
        "packed.bin": (
            "bba8dbb889a1f75f33d8902bbd8ad17defb1fe23d2696c5d842d5df786900425"
        ),
        "plan.json": (
            "20525e84af30c39e47934787757204dd18e6b3eeda6f6db82c9a50171a417331"
        ),
        "recipe.json": (
            "22d442809e62dd582bbe56a8e5e8a0194430dd0ee48911cfef74b90331085ea1"
        ),
        "reference.json": (
            "738b1c6b445b36b19170c4288c291223f9cbe488872f346e0cb42b7dfa204201"
        ),
        "tokenizer.json": (
            "0b7a2277cb400029cce6fcebe6042745012b6cfbf1d312f93412e1b8f604893b"
        ),
    },
    "zh-v8k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "00ee66d09069a62024d3a62dd89c53064cdcdff15eb4d13812f4ed9e1bc32192"
        ),
        "packed.bin": (
            "0af3e4badb3fb4f404bd4c254539447c3218afd75a0f669af2ca8413a243369d"
        ),
        "plan.json": (
            "35590977057b49fd8c9c1638fd968251ff9488097f665f37e679b007fe2280db"
        ),
        "recipe.json": (
            "74689f8d29418d12b64ca1f1592767ed9903543b2bfb4694b69605281195ea20"
        ),
        "reference.json": (
            "e267e93aa3735092f922f3e6fac238b8f51905ae027efc438b24bd880086ebdf"
        ),
        "tokenizer.json": (
            "46005e0b705c3ed90be77bd23d2fdd777dbac90a67a8271ef097aa4f3f062ef4"
        ),
    },
}

# The Lab of the two multilingual models, and the dataset that they were scored on.
MULTILINGUAL_LAB_REPO = "veeso/usem-lab-multilingual"
MULTILINGUAL_LAB_REVISION = "a61fbe02dd1d051f69e1a56f12faa5b6aa2d38cf"
MULTILINGUAL_DATASET = (
    "veeso/usem-corpus-multilingual",
    "3408a47b61c6184392eaae164b669b0ff69fe08f",
)
MULTILINGUAL_LAB_SHA256 = {
    "multilingual-500k-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "f7a05af5d8b635c8c0f2dd99b8bc2760cc48df8cbd1dfdaa085dda39297e5f1e"
        ),
        "packed.bin": (
            "30c884b47089a61a70a5febe1fbc91c0980b62da75e7ef02edbaccf817bb3870"
        ),
        "recipe.json": (
            "614b4baa1aca0236825e49c0a5056435e5350c3419c8c10fabc9aaefba7c7df3"
        ),
        "reference.json": (
            "4ce360152945692f594c90223df7d25c810168dcef56e8b6c1c96a3dc954205c"
        ),
        "tokenizer.json": (
            "cb5ce91cfa0488dc6a00477ec8f89ac52cf2d028db62521d76d0f5cab8d3bd14"
        ),
    },
    "multilingual-1m-d64-int8-row": {
        "config.json": (
            "daca3be0a92d3209b1b4015016466c2fda6a059ec55cca85b0ccdeb9db7b5421"
        ),
        "model.safetensors": (
            "eaa83fd552b791372b3788c5f5600a5050e5567c7578e464d81b529711632f88"
        ),
        "packed.bin": (
            "d28509c9fe6a74e70a5d84e71f85d7388296511fb6c4d1fb776c222952c459fa"
        ),
        "recipe.json": (
            "8d72aba73bb56fffb382b3d76343c82e273545723e8e52e104951775236b5701"
        ),
        "reference.json": (
            "26169a26e5baf13897c19836acd01c34e16d5dd772214cc70d7f1db35295f855"
        ),
        "tokenizer.json": (
            "a29f7736da1b2acf85768b209b2d8738361ffd6088d0115d75fb540faf22f058"
        ),
    },
}

# Revision of each language edition repository, with its README and board.json.
EDITION_MODELS = {
    "usem-500k-it": ("veeso/usem-500k-it", "8fb69bf6f021392b54835311f52c394b5af00b9f"),
    "usem-1m-it": ("veeso/usem-1m-it", "af6688ede9dec39d2b47e18aa4d1d3acdbf699ac"),
    "usem-500k-fr": ("veeso/usem-500k-fr", "e4a18e61a3e5eca253e16dab372e8521af642c71"),
    "usem-1m-fr": ("veeso/usem-1m-fr", "16704389c92b6807c5dd000d765f5859f06ce89b"),
    "usem-500k-de": ("veeso/usem-500k-de", "1f8289da733d7c8e99cdac756c45576bf0752afd"),
    "usem-1m-de": ("veeso/usem-1m-de", "5394b6d933e8358199f0ff4e7f41defe6bc2d1c3"),
    "usem-500k-zh": ("veeso/usem-500k-zh", "40ed248165271978c048126e986357bc6785cbea"),
    "usem-1m-zh": ("veeso/usem-1m-zh", "7a2e2a6b22ebd2c9ebe8783ccfc3feb41acf8c72"),
    "usem-500k-es": ("veeso/usem-500k-es", "ecb8d50cd07c624e66dd9fe7a5008b5ffdf80427"),
    "usem-1m-es": ("veeso/usem-1m-es", "9196153e46541a34dc457de6699167206376406a"),
}
