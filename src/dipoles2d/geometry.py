"""Geometry helpers for finite periodic 2D dipolar systems.

The paper studies a homogeneous system in a rectangular periodic simulation
cell.  Gas calculations use a square cell; solid calculations use a rectangular
cell commensurate with a triangular lattice.  All coordinates in this package
are dimensionless, measured in units of the dipolar length r0, so the density
argument is exactly the paper's x = n r0^2.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class Box:
    """Axis-aligned periodic simulation cell."""

    lengths: Array

    def __post_init__(self) -> None:
        lengths = np.asarray(self.lengths, dtype=float)
        if lengths.shape != (2,):
            raise ValueError("Box lengths must be a two-element array.")
        if np.any(lengths <= 0.0):
            raise ValueError("Box lengths must be positive.")
        object.__setattr__(self, "lengths", lengths)

    @property
    def lx(self) -> float:
        return float(self.lengths[0])

    @property
    def ly(self) -> float:
        return float(self.lengths[1])

    @property
    def area(self) -> float:
        return float(self.lx * self.ly)

    @property
    def cutoff_length(self) -> float:
        """The L = min(Lx, Ly) used by the paper for tails and Jastrow matching."""

        return float(np.min(self.lengths))

    def wrap(self, positions: Array) -> Array:
        """Return positions mapped back into the primary periodic cell."""

        return np.mod(positions, self.lengths)

    def delta(self, a: Array, b: Array) -> Array:
        """Minimum-image displacement a - b under rectangular PBCs."""

        d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
        return d - self.lengths * np.rint(d / self.lengths)


@dataclass(frozen=True)
class Lattice:
    """Triangular lattice and its commensurate rectangular box."""

    sites: Array
    box: Box
    spacing: float


def square_box(n_particles: int, density: float) -> Box:
    """Create the square gas-phase cell for N particles at density n r0^2."""

    if n_particles <= 0:
        raise ValueError("n_particles must be positive.")
    if density <= 0:
        raise ValueError("density must be positive.")
    length = sqrt(n_particles / density)
    return Box(np.array([length, length], dtype=float))


def triangular_lattice(nx: int, ny: int, density: float) -> Lattice:
    """Build a rectangular cell containing a triangular lattice.

    A triangular lattice with lattice constant a has primitive-cell area
    sqrt(3) a^2 / 2.  The row-staggered representation below has one particle
    per rectangle of width a and height sqrt(3) a / 2, and therefore exactly the
    same area.  Requiring an even number of rows makes the half-row shifts
    periodic across the y boundary.
    """

    if nx <= 0 or ny <= 0:
        raise ValueError("lattice dimensions must be positive.")
    if ny % 2:
        raise ValueError("ny must be even for a row-shifted triangular PBC cell.")
    if density <= 0:
        raise ValueError("density must be positive.")

    spacing = sqrt(2.0 / (sqrt(3.0) * density))
    row_height = sqrt(3.0) * spacing / 2.0
    box = Box(np.array([nx * spacing, ny * row_height], dtype=float))

    sites = []
    for iy in range(ny):
        x_shift = 0.5 * spacing * (iy % 2)
        for ix in range(nx):
            sites.append(((ix * spacing + x_shift) % box.lx, iy * row_height))

    return Lattice(np.asarray(sites, dtype=float), box, spacing)


def infer_triangular_shape(n_particles: int) -> tuple[int, int]:
    """Choose a near-square even-row triangular shape for a requested N.

    Production configs pin the shape explicitly.  This helper is mostly for
    quick runs and tests where a convenient commensurate shape is enough.
    """

    if n_particles <= 0:
        raise ValueError("n_particles must be positive.")
    candidates: list[tuple[float, int, int]] = []
    for ny in range(2, n_particles + 1, 2):
        if n_particles % ny:
            continue
        nx = n_particles // ny
        # Physical aspect ratio of the row-staggered triangular rectangle.
        aspect = nx / (ny * sqrt(3.0) / 2.0)
        candidates.append((abs(np.log(aspect)), nx, ny))
    if not candidates:
        raise ValueError(f"Could not make an even-row triangular lattice for N={n_particles}.")
    _, nx, ny = min(candidates)
    return nx, ny


def pairwise_minimum_images(positions: Array, box: Box) -> tuple[Array, Array]:
    """Return all pair displacements and distances as dense NxN arrays."""

    positions = np.asarray(positions, dtype=float)
    d = positions[:, None, :] - positions[None, :, :]
    d = d - box.lengths * np.rint(d / box.lengths)
    r = np.linalg.norm(d, axis=-1)
    return d, r

