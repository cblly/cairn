"""Built-in synthetic data (Gaussian blobs), so demos and tests need no dataset or scikit-learn."""

from __future__ import annotations

import numpy as np

from cairn.ml.data import Dataset


def make_blobs(n: int, *, features: int = 8, classes: int = 3, spread: float = 1.0,
               world_seed: int = 0, sample_seed: int = 0) -> Dataset:
    """`world_seed` fixes the class centres (shared by everyone); `sample_seed` picks the samples."""
    centres = np.random.default_rng(world_seed).normal(size=(classes, features)) * 1.6
    rng = np.random.default_rng([world_seed, sample_seed, 17])
    y = rng.integers(0, classes, size=n).astype(np.int64)
    x = centres[y] + rng.normal(size=(n, features)) * spread
    return Dataset(x=x.astype(np.float32), y=y)
