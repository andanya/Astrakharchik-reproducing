from __future__ import annotations

import numpy as np

from dipoles2d.config import load_yaml, system_from_config, trial_from_config
from dipoles2d.dmc import DMCSettings, _evaluate_walkers, run_dmc, tail_correction_per_particle
from dipoles2d.initial import make_initial_positions


def test_dmc_smoke_run_is_finite() -> None:
    config = load_yaml("configs/quick/gas_smoke.yaml")
    _, lattice, n_particles = system_from_config(config)
    trial = trial_from_config(config)
    settings = DMCSettings(**config["dmc"])
    result = run_dmc(
        trial,
        density=float(config["density"]),
        phase=str(config["phase"]),
        n_particles=n_particles,
        settings=settings,
        sites=lattice.sites if lattice is not None else None,
    )
    assert result.block_energies.size > 0
    assert np.isfinite(result.energy_mean)
    assert tail_correction_per_particle(float(config["density"]), n_particles) > 0.0


def test_batched_walker_evaluation_matches_single_path() -> None:
    config = load_yaml("configs/quick/solid_smoke.yaml")
    box, lattice, n_particles = system_from_config(config)
    assert lattice is not None
    trial = trial_from_config(config)
    rng = np.random.default_rng(123)
    walkers = np.array(
        [
            make_initial_positions(
                phase="solid",
                box=box,
                rng=rng,
                n_particles=n_particles,
                sites=lattice.sites,
            )
            for _ in range(3)
        ]
    )
    grad_single, energy_single = _evaluate_walkers(trial, walkers, batch_size=1)
    grad_batch, energy_batch = _evaluate_walkers(trial, walkers, batch_size=3)
    np.testing.assert_allclose(grad_batch, grad_single)
    np.testing.assert_allclose(energy_batch, energy_single)
