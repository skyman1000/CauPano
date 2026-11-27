"""Explicit post-adapter eval state and read-only transformer fingerprints."""

EVAL_POLICY = "post_lora_recursive_eval_v1"


def enforce_inference_eval(module):
    """Call after attaching adapters, before offload; inference_mode is not eval."""
    module.requires_grad_(False).eval()
    active = [name for name, child in module.named_modules() if child.training]
    if active:
        raise RuntimeError(f"Inference modules still training: {active[:20]}")
    return EVAL_POLICY
