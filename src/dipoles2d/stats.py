"""Small statistical helpers used by samplers and postprocessing."""

from __future__ import annotations

import numpy as np


def mean_and_stderr(values: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float("nan")
    return float(np.mean(arr)), float(np.std(arr, ddof=1) / np.sqrt(arr.size))


def block_means(values: np.ndarray, block_size: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    n_blocks = arr.size // block_size
    if n_blocks == 0:
        return np.asarray([], dtype=float)
    return arr[: n_blocks * block_size].reshape(n_blocks, block_size).mean(axis=1)

