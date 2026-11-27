"""Read conditioning caches and training settings produced before the current recipe."""

CACHE_ENCODERS = (
    {
        "cache_paired.py": "a94a14b2feb7df59f641b094859c730e75c9077557cc947768cf580a1469dd6a",
        "paired_data.py": "01a362b2c07dc2c225547c8c3c7f849d7d5a1033abb78769c69dca1a53412ed4",
    },
    {
        "cache.py": "7f01ffe07f14ae73ff555be4833dd796b176d023777ae39cf151e1c11abcb66f",
        "data.py": "227df2ef9b231120a40054f58aad862d33174b6b64b620ae2e563dce326cd272",
    },
)

RETIRED_OPTIONS = {
    "lambda_seam": 0.0,
    "perspective_weight": 0.5,
    "schedule": "panorama",
    "geometry_backend": "upstream",
    "lr_schedule": "repo-step",
    "max_grad_norm": None,
    "profile": "repo-panorama-paired-face2",
    "perspective_manifest": None,
    "perspective_sha256": None,
    "actual_perspective_count": 0,
    "official_full_training_only": False,
    "allow_unverified_split": False,
    "allow_missing_house_identity": False,
    "init_lora": None,
    "vae_tiling": False,
}
