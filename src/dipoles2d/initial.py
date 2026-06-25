"""Initial configurations for gas and crystal walkers."""

from __future__ import annotations

from math import ceil, sqrt

import numpy as np

from .geometry import Array, Box


def grid_positions(n_particles: int, box: Box) -> Array:
    """Place particles on a nearly square grid before random jittering."""

    nx = ceil(sqrt(n_particles * box.lx / box.ly))
    ny = ceil(n_particles / nx)
    xs = (np.arange(nx) + 0.5) * box.lx / nx
    ys = (np.arange(ny) + 0.5) * box.ly / ny
    positions = np.array([(x, y) for y in ys for x in xs], dtype=float)
    return positions[:n_particles]


def make_initial_positions(
    *,
    phase: str,
    box: Box,
    rng: np.random.Generator,
    n_particles: int,
    sites: Array | None = None,
    jitter_fraction: float = 0.15,
) -> Array:
    """Build a well-behaved starting configuration.

    Completely random starts often create near-coincident dipoles and enormous
    1/r^3 local energies.  Starting from a weakly jittered grid/lattice only
    reduces thermalization time; the subsequent VMC/DMC walks sample the target
    distributions.
    """

    if phase == "solid":
        if sites is None:
            raise ValueError("solid starts require lattice sites.")
        base = np.asarray(sites, dtype=float)
        scale = sqrt(box.area / n_particles)
    elif phase == "gas":
        base = grid_positions(n_particles, box)
        scale = sqrt(box.area / n_particles)
    else:
        raise ValueError("phase must be 'gas' or 'solid'.")

    jitter = rng.normal(scale=jitter_fraction * scale, size=base.shape)
    return box.wrap(base + jitter)

