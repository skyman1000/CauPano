"""New experiment entry; original Observer implementations and frozen models."""

import hashlib


class SeededProvider:
    """Keep existing JSON repair policy, record experiment-specific local seeds."""

    def __init__(self, inner, seed):
        self.inner = inner
        self.seed = seed

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def ask(self, image, prompt, path, **kwargs):
        kwargs["seed"] = self.seed + kwargs.get("seed", 3407) - 3407
        return self.inner.ask(image, prompt, path, **kwargs)


def stage_seed(seed, name):
    return int(hashlib.sha256((str(seed) + ":" + name).encode()).hexdigest()[:8], 16) % (2**31 - 1)
