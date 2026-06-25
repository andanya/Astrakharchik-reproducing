"""Variational Monte Carlo utilities.

VMC is used here for two tasks that mirror the workflow in the paper:

1. generate reasonable starting walkers distributed approximately as Psi_T^2;
2. scan Rmatch and alpha to minimize the variational energy before DMC.

The production estimates should come from DMC, not VMC.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Array
from .initial import make_initial_positions
from .stats import mean_and_stderr
from .trial import TrialWavefunction


@dataclass(frozen=True)
class VMCSettings:
    steps: int = 1_000
    burn_in: int = 200
    thin: int = 10
    step_size: float | None = None
    seed: int = 1234


@dataclass(frozen=True)
class VMCResult:
    energies: Array
    final_positions: Array
    acceptance: float
    samples: Array | None = None

    @property
    def energy_mean(self) -> float:
        return mean_and_stderr(self.energies)[0]

    @property
    def energy_stderr(self) -> float:
        return mean_and_stderr(self.energies)[1]


def _default_step_size(trial: TrialWavefunction, n_particles: int) -> float:
    mean_spacing = np.sqrt(trial.box.area / n_particles)
    return 0.35 * float(mean_spacing)


def metropolis_walk(
    trial: TrialWavefunction,
    initial_positions: Array,
    settings: VMCSettings,
) -> VMCResult:
    """Sample one Markov chain from |Psi_T|^2 with particle Metropolis moves."""

    rng = np.random.default_rng(settings.seed)
    positions = trial.box.wrap(np.asarray(initial_positions, dtype=float).copy())
    n_particles = positions.shape[0]
    step_size = settings.step_size or _default_step_size(trial, n_particles)
    log_psi = trial.log_value(positions)
    energies: list[float] = []
    samples: list[Array] = []
    accepted = 0
    proposed = 0

    for step in range(settings.steps):
        particle = int(rng.integers(0, n_particles))
        candidate = positions.copy()
        candidate[particle] = trial.box.wrap(
            candidate[particle] + rng.normal(scale=step_size, size=2)
        )
        candidate_log_psi = trial.log_value(candidate)
        # The stationary VMC distribution is Psi_T^2, hence the factor of two.
        if np.log(rng.random()) < 2.0 * (candidate_log_psi - log_psi):
            positions = candidate
            log_psi = candidate_log_psi
            accepted += 1
        proposed += 1

        if step >= settings.burn_in and (step - settings.burn_in) % settings.thin == 0:
            energies.append(trial.local_energy(positions) / n_particles)
            samples.append(positions.copy())

    return VMCResult(
        energies=np.asarray(energies, dtype=float),
        final_positions=positions,
        acceptance=accepted / max(proposed, 1),
        samples=np.asarray(samples, dtype=float) if samples else None,
    )


def prepare_walkers(
    trial: TrialWavefunction,
    *,
    n_walkers: int,
    n_particles: int,
    settings: VMCSettings,
    phase: str,
    sites: Array | None,
    jitter_fraction: float = 0.15,
) -> Array:
    """Create and lightly VMC-equilibrate an ensemble of independent walkers."""

    rng = np.random.default_rng(settings.seed)
    walkers = []
    for walker_id in range(n_walkers):
        initial = make_initial_positions(
            phase=phase,
            box=trial.box,
            rng=rng,
            n_particles=n_particles,
            sites=sites,
            jitter_fraction=jitter_fraction,
        )
        chain_settings = VMCSettings(
            steps=settings.steps,
            burn_in=min(settings.burn_in, settings.steps),
            thin=max(settings.thin, settings.steps + 1),
            step_size=settings.step_size,
            seed=settings.seed + walker_id + 1,
        )
        walkers.append(metropolis_walk(trial, initial, chain_settings).final_positions)
    return np.asarray(walkers, dtype=float)
