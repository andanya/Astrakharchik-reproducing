from __future__ import annotations

import numpy as np

from dipoles2d.geometry import Box, square_box, triangular_lattice


def test_minimum_image_delta_wraps_short_way() -> None:
    box = Box(np.array([10.0, 8.0]))
    delta = box.delta(np.array([9.5, 0.2]), np.array([0.4, 7.7]))
    np.testing.assert_allclose(delta, np.array([-0.9, 0.5]))


def test_square_box_has_requested_density() -> None:
    box = square_box(16, 4.0)
    assert box.area == 4.0


def test_triangular_lattice_density_and_count() -> None:
    lattice = triangular_lattice(4, 6, density=32.0)
    assert lattice.sites.shape == (24, 2)
    np.testing.assert_allclose(lattice.sites.shape[0] / lattice.box.area, 32.0)

