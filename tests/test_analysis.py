from __future__ import annotations

import numpy as np

from dipoles2d.analysis import (
    ThermodynamicEnergy,
    energy_model,
    estimate_transition,
    finite_size_extrapolate,
    locate_crossing,
)


def test_locate_crossing_uses_supplied_coefficients_only() -> None:
    gas_params = np.array([1.0, 0.5, 0.0])
    solid_params = np.array([0.8, 1.0, 0.0])
    critical = locate_crossing(gas_params, solid_params, bracket=(1.0, 1000.0))
    assert 35.0 < critical < 45.0


def test_finite_size_extrapolation_recovers_intercept() -> None:
    records = []
    for n in [64, 144, 256, 400]:
        records.append(
            {
                "phase": "gas",
                "density": 32.0,
                "n_particles": n,
                "energy_tail_corrected": 10.0 + 3.0 / np.sqrt(n),
                "energy_stderr": 0.01,
            }
        )
    row = finite_size_extrapolate(records)[0]
    assert abs(row.energy - 10.0) < 1.0e-8


def test_transition_bootstrap_accepts_synthetic_rows() -> None:
    gas_params = np.array([1.0, 0.5, 0.0])
    solid_params = np.array([0.8, 1.0, 0.0])
    expected = locate_crossing(gas_params, solid_params, bracket=(1.0, 1000.0))
    rows = []
    densities = np.array([16.0, 32.0, 48.0, 64.0, 96.0])
    for phase, params in [("gas", gas_params), ("solid", solid_params)]:
        for density in densities:
            rows.append(
                ThermodynamicEnergy(
                    phase=phase,
                    density=float(density),
                    energy=float(energy_model(density, *params)),
                    stderr=1.0,
                    slope=0.0,
                    n_points=4,
                )
            )
    estimate = estimate_transition(rows, n_bootstrap=50, seed=1)
    assert abs(estimate.critical_density - expected) < 1.0e-8
