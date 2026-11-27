"""Explicit precision and reproducible sample / loss RNG policy for oracle v2."""

import torch


def learning_rate(lr, warmup, step):
    return lr * min(1.0, (step + 1) / max(1, warmup))


class EpochSampler:
    """Every sample once per shuffled pass; random access supports exact resume.

    The stream is independent of posterior/noise/timestep random draws. A batch
    may straddle two passes; no examples are dropped at pass boundaries.
    """

    def __init__(self, size, seed):
        if size < 1:
            raise ValueError("Empty training set")
        self.size, self.seed = size, seed
        self.epoch, self.permutation = None, None

    def index(self, microbatch):
        epoch, position = divmod(microbatch, self.size)
        if self.epoch != epoch:
            generator = torch.Generator().manual_seed(self.seed + epoch)
            self.permutation = torch.randperm(self.size, generator=generator).tolist()
            self.epoch = epoch
        return self.permutation[position]
