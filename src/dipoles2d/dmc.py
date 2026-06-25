"""Importance-sampled diffusion Monte Carlo.

The dimensionless Hamiltonian used throughout is

    H = -1/2 sum_i nabla_i^2 + sum_{j<k} 1 / r_jk^3,

with lengths measured in r0 and energies in hbar^2/(M r0^2).  For
f(R,tau)=Psi_T(R) Phi(R,tau), the importance-sampled imaginary-time equation
contains:

* diffusion with variance dt in each Cartesian coordinate because D=1/2;
* drift by grad log(Psi_T) dt, since F=2 grad log(Psi_T) and D F = grad log(Psi_T);
* branching weight exp[-0.5 (E_L(R)+E_L(R') - 2 E_ref) dt].

We keep a fixed walker population by systematic resampling.  This is a standard
stochastic-reconfiguration version of DMC; it is less fussy than literal
birth/death branching for reproducibility and tests, while preserving the same
short-time Green-function structure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Array
from .stats import mean_and_stderr
from .trial import TrialWavefunction
from .vmc import VMCSettings, prepare_walkers


@dataclass(frozen=True)
class DMCSettings:
    walkers: int = 256
    steps: int = 2_000
    equilibration: int = 500
    block_size: int = 25
    time_step: float = 2.0e-5
    seed: int = 5678
    max_log_weight: float = 50.0
    drift_clip: float | None = None
    pre_vmc_steps: int = 200
    sample_stride: int = 0
    max_snapshots: int = 256
    walker_batch_size: int = 16


@dataclass(frozen=True)
class DMCResult:
    density: float
    phase: str
    n_particles: int
    settings: DMCSettings
    block_energies: Array
    final_walkers: Array
    snapshots: Array | None
    effective_sample_size: Array

    @property
    def energy_mean(self) -> float:
        return mean_and_stderr(self.block_energies)[0]

    @property
    def energy_stderr(self) -> float:
        return mean_and_stderr(self.block_energies)[1]


def tail_correction_per_particle(density: float, n_particles: int) -> float:
    """Paper's finite-size tail correction in our dimensionless energy units."""

    return float(2.0 * np.pi * density**1.5 / np.sqrt(n_particles))


def run_dmc(
    trial: TrialWavefunction,
    *,
    density: float,
    phase: str,
    n_particles: int,
    settings: DMCSettings,
    sites: Array | None = None,
    initial_walkers: Array | None = None,
) -> DMCResult:
    """Run a fixed-population importance-sampled DMC calculation."""

    if settings.walkers <= 0:
        raise ValueError("settings.walkers must be positive.")
    if settings.steps <= settings.equilibration:
        raise ValueError("DMC steps must exceed equilibration.")
    if settings.block_size <= 0:
        raise ValueError("block_size must be positive.")
    if settings.time_step <= 0.0:
        raise ValueError("time_step must be positive.")

    rng = np.random.default_rng(settings.seed)
    if initial_walkers is None:
        initial_walkers = prepare_walkers(
            trial,
            n_walkers=settings.walkers,
            n_particles=n_particles,
            settings=VMCSettings(
                steps=settings.pre_vmc_steps,
                burn_in=max(0, settings.pre_vmc_steps // 2),
                thin=max(settings.pre_vmc_steps + 1, 1),
                seed=settings.seed,
            ),
            phase=phase,
            sites=sites,
        )
    walkers = trial.box.wrap(np.asarray(initial_walkers, dtype=float).copy())
    if walkers.shape != (settings.walkers, n_particles, 2):
        raise ValueError(
            f"initial_walkers must have shape {(settings.walkers, n_particles, 2)}."
        )

    gradients, local_energies = _evaluate_walkers(
        trial, walkers, batch_size=settings.walker_batch_size
    )
    reference_energy = float(np.mean(local_energies))
    step_energies: list[float] = []
    block_energies: list[float] = []
    ess_values: list[float] = []
    snapshots: list[Array] = []

    sqrt_dt = np.sqrt(settings.time_step)
    for step in range(settings.steps):
        drift = gradients * settings.time_step
        if settings.drift_clip is not None:
            drift = _clip_vectors(drift, settings.drift_clip)
        proposals = trial.box.wrap(walkers + drift + sqrt_dt * rng.normal(size=walkers.shape))
        proposal_gradients, proposal_energies = _evaluate_walkers(
            trial, proposals, batch_size=settings.walker_batch_size
        )

        log_weights = (
            -0.5
            * (local_energies + proposal_energies - 2.0 * reference_energy)
            * settings.time_step
        )
        log_weights = np.clip(log_weights - np.max(log_weights), -settings.max_log_weight, 0.0)
        weights = np.exp(log_weights)
        probabilities = weights / np.sum(weights)
        ess_values.append(float(1.0 / np.sum(probabilities * probabilities)))
        chosen = _systematic_resample(probabilities, rng)

        walkers = proposals[chosen]
        gradients = proposal_gradients[chosen]
        local_energies = proposal_energies[chosen]
        mean_energy = float(np.mean(local_energies))
        reference_energy = 0.95 * reference_energy + 0.05 * mean_energy

        if step >= settings.equilibration:
            per_particle = mean_energy / n_particles
            step_energies.append(per_particle)
            if len(step_energies) == settings.block_size:
                block_energies.append(float(np.mean(step_energies)))
                step_energies.clear()
            if (
                settings.sample_stride > 0
                and (step - settings.equilibration) % settings.sample_stride == 0
                and len(snapshots) < settings.max_snapshots
            ):
                snapshots.append(walkers.copy())

    if step_energies:
        block_energies.append(float(np.mean(step_energies)))

    return DMCResult(
        density=density,
        phase=phase,
        n_particles=n_particles,
        settings=settings,
        block_energies=np.asarray(block_energies, dtype=float),
        final_walkers=walkers,
        snapshots=np.asarray(snapshots, dtype=float) if snapshots else None,
        effective_sample_size=np.asarray(ess_values, dtype=float),
    )


def _evaluate_walkers(
    trial: TrialWavefunction, walkers: Array, *, batch_size: int = 16
) -> tuple[Array, Array]:
    gradients = np.empty_like(walkers)
    local_energies = np.empty(walkers.shape[0], dtype=float)
    if batch_size <= 1:
        for idx, positions in enumerate(walkers):
            gradients[idx], local_energies[idx] = trial.local_quantities(positions)
        return gradients, local_energies

    for start in range(0, walkers.shape[0], batch_size):
        stop = min(start + batch_size, walkers.shape[0])
        gradients[start:stop], local_energies[start:stop] = _evaluate_batch(
            trial, walkers[start:stop]
        )
    return gradients, local_energies


def _evaluate_batch(trial: TrialWavefunction, positions: Array) -> tuple[Array, Array]:
    batch, n_particles, _ = positions.shape
    d = positions[:, :, None, :] - positions[:, None, :, :]
    d = d - trial.box.lengths * np.rint(d / trial.box.lengths)
    r = np.linalg.norm(d, axis=-1)
    mask = ~np.eye(n_particles, dtype=bool)
    safe_r = np.where(mask[None, :, :], r, 1.0)

    up_flat, upp_flat = trial.pair.derivatives(safe_r[:, mask])
    up = np.zeros_like(r)
    upp = np.zeros_like(r)
    up[:, mask] = up_flat
    upp[:, mask] = upp_flat
    coeff = np.zeros_like(r)
    coeff[:, mask] = up[:, mask] / safe_r[:, mask]

    gradients = np.sum(coeff[:, :, :, None] * d, axis=2)
    laplacian = np.sum(upp + np.where(mask[None, :, :], up / safe_r, 0.0), axis=2)

    inv_r3 = np.zeros_like(r)
    inv_r3[:, mask] = safe_r[:, mask] ** -3.0
    potential = 0.5 * np.sum(inv_r3, axis=(1, 2))

    if trial.phase == "solid":
        assert trial.sites is not None
        d_site = trial.box.delta(positions, trial.sites[None, :, :])
        gradients += -2.0 * trial.alpha * d_site
        laplacian += -4.0 * trial.alpha

    kinetic = -0.5 * (np.sum(laplacian, axis=1) + np.sum(gradients * gradients, axis=(1, 2)))
    return gradients.reshape(batch, n_particles, 2), kinetic + potential


def _systematic_resample(probabilities: Array, rng: np.random.Generator) -> Array:
    n = probabilities.size
    positions = (rng.random() + np.arange(n)) / n
    cdf = np.cumsum(probabilities)
    return np.searchsorted(cdf, positions, side="right")


def _clip_vectors(vectors: Array, max_norm: float) -> Array:
    norms = np.linalg.norm(vectors, axis=-1)
    scale = np.ones_like(norms)
    mask = norms > max_norm
    scale[mask] = max_norm / norms[mask]
    return vectors * scale[..., None]
