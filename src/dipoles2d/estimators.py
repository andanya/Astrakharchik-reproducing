"""Correlation-function estimators for postprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Array
from .stats import mean_and_stderr
from .trial import TrialWavefunction


@dataclass(frozen=True)
class OBDMEstimate:
    radii: Array
    values: Array
    stderrs: Array


def estimate_obdm(
    samples: Array,
    trial: TrialWavefunction,
    radii: Array,
    *,
    n_directions: int = 8,
    particles_per_sample: int = 4,
    seed: int = 2468,
    max_samples: int | None = None,
) -> OBDMEstimate:
    """Estimate the normalized one-body density matrix g1(r)/g1(0).

    For a homogeneous Bose system,

        g1(s) / g1(0) = < Psi_T(R with one particle shifted by s) / Psi_T(R) >

    in a VMC distribution.  With DMC walker samples the same ratio gives the
    mixed estimator used in the extrapolated estimate 2*g1_mixed - g1_vmc.
    Random directions restore rotational averaging without requiring a dense
    angular grid.
    """

    rng = np.random.default_rng(seed)
    flat = _flatten_samples(samples)
    if max_samples is not None and flat.shape[0] > max_samples:
        chosen = rng.choice(flat.shape[0], size=max_samples, replace=False)
        flat = flat[chosen]
    if flat.shape[0] == 0:
        raise ValueError("No samples were supplied for OBDM estimation.")

    radii = np.asarray(radii, dtype=float)
    values = []
    stderrs = []
    n_particles = flat.shape[1]
    particles_per_sample = min(particles_per_sample, n_particles)

    for radius in radii:
        sample_means = []
        for positions in flat:
            base_log = trial.log_value(positions)
            particles = rng.choice(n_particles, size=particles_per_sample, replace=False)
            ratios = []
            for particle in particles:
                angles = rng.uniform(0.0, 2.0 * np.pi, size=n_directions)
                for angle in angles:
                    shifted = positions.copy()
                    displacement = radius * np.array([np.cos(angle), np.sin(angle)])
                    shifted[particle] = trial.box.wrap(shifted[particle] + displacement)
                    log_ratio = trial.log_value(shifted) - base_log
                    ratios.append(float(np.exp(np.clip(log_ratio, -80.0, 80.0))))
            sample_means.append(float(np.mean(ratios)))
        mean, stderr = mean_and_stderr(np.asarray(sample_means, dtype=float))
        values.append(mean)
        stderrs.append(stderr)

    return OBDMEstimate(radii=radii, values=np.asarray(values), stderrs=np.asarray(stderrs))


def extrapolate_obdm(mixed: OBDMEstimate, variational: OBDMEstimate) -> OBDMEstimate:
    if not np.allclose(mixed.radii, variational.radii):
        raise ValueError("Mixed and variational OBDM radii differ.")
    values = 2.0 * mixed.values - variational.values
    stderrs = np.sqrt((2.0 * mixed.stderrs) ** 2 + variational.stderrs**2)
    return OBDMEstimate(radii=mixed.radii, values=values, stderrs=stderrs)


def condensate_fraction_from_plateau(
    obdm: OBDMEstimate,
    *,
    min_radius_fraction: float = 0.7,
) -> tuple[float, float]:
    """Average the large-r plateau as n0/n."""

    if not (0.0 <= min_radius_fraction < 1.0):
        raise ValueError("min_radius_fraction must be in [0, 1).")
    cutoff = min_radius_fraction * float(np.max(obdm.radii))
    mask = obdm.radii >= cutoff
    if not np.any(mask):
        raise ValueError("No OBDM bins were selected for the plateau.")
    errors = np.where(obdm.stderrs[mask] > 0.0, obdm.stderrs[mask], np.nan)
    if np.all(~np.isfinite(errors)):
        return mean_and_stderr(obdm.values[mask])
    weights = 1.0 / np.nan_to_num(errors, nan=np.nanmax(errors)) ** 2
    value = float(np.sum(weights * obdm.values[mask]) / np.sum(weights))
    stderr = float(np.sqrt(1.0 / np.sum(weights)))
    return value, stderr


def _flatten_samples(samples: Array) -> Array:
    arr = np.asarray(samples, dtype=float)
    if arr.ndim == 4:
        return arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2], arr.shape[3])
    if arr.ndim == 3:
        return arr
    raise ValueError("samples must have shape (S,N,2) or (S,W,N,2).")

