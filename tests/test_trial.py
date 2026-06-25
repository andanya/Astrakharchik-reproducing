from __future__ import annotations

import numpy as np

from dipoles2d.geometry import square_box
from dipoles2d.trial import PairJastrow, make_trial


def test_pair_jastrow_matches_value_and_slope() -> None:
    pair = PairJastrow(box_length=10.0, match_distance=2.5)
    eps = 1.0e-6
    left_u = pair.log_value(np.array([2.5 - eps]))[0]
    right_u = pair.log_value(np.array([2.5 + eps]))[0]
    left_up = pair.derivatives(np.array([2.5 - eps]))[0][0]
    right_up = pair.derivatives(np.array([2.5 + eps]))[0][0]
    assert abs(left_u - right_u) < 1.0e-5
    assert abs(left_up - right_up) < 1.0e-5


def test_pair_jastrow_is_flat_after_half_box() -> None:
    pair = PairJastrow(box_length=10.0, match_distance=2.5)
    assert pair.log_value(np.array([5.1]))[0] == 0.0
    up, upp = pair.derivatives(np.array([5.1]))
    assert up[0] == 0.0
    assert upp[0] == 0.0


def test_trial_gradient_matches_finite_difference() -> None:
    box = square_box(3, density=1.0)
    trial = make_trial(
        phase="gas",
        box=box,
        match_distance_fraction=0.2,
    )
    positions = np.array([[0.2, 0.3], [0.9, 0.4], [1.2, 1.1]], dtype=float)
    gradient, _ = trial.gradient_and_laplacian(positions)
    eps = 1.0e-6
    plus = positions.copy()
    minus = positions.copy()
    plus[0, 0] += eps
    minus[0, 0] -= eps
    finite_difference = (trial.log_value(plus) - trial.log_value(minus)) / (2.0 * eps)
    np.testing.assert_allclose(gradient[0, 0], finite_difference, rtol=2.0e-4, atol=2.0e-4)


def test_local_energy_is_finite_for_regular_configuration() -> None:
    box = square_box(4, density=4.0)
    trial = make_trial(phase="gas", box=box, match_distance_fraction=0.2)
    positions = np.array([[0.15, 0.15], [0.85, 0.2], [0.2, 0.8], [0.75, 0.75]])
    assert np.isfinite(trial.local_energy(positions))

