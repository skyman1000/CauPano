"""Check resume settings; training source hashes are provenance, not a lock."""


def config_differences(previous, current, *, inference=False):
    # Editing inference, diagnostics or comments must not invalidate training
    # checkpoints. Keep hashes in saved configs for provenance only. Model,
    # data/cache identity and training settings still have to match.
    # Existing inference output reuse remains strict, including LoRA scale.
    ignored = set() if inference else {"source_hashes"}
    if not inference and previous.get("lr_schedule") == current.get("lr_schedule") == "repo-step":
        # Only the run length changes when ending at epoch 15. Step warmup is independent.
        ignored.add("epochs")
    missing = object()
    return sorted(
        k
        for k in (previous.keys() | current.keys()) - ignored
        if previous.get(k, missing) != current.get(k, missing)
    )
