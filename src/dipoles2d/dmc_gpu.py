"""GPU diffusion Monte Carlo backend (CuPy).

This is a faithful, on-device port of :mod:`dipoles2d.dmc`.  The expensive part
of the original CPU implementation is the ``walkers * steps * N^2`` pair
evaluation in :func:`dipoles2d.dmc._evaluate_batch`.  Here the entire walker
population is propagated on the GPU, with walkers processed in chunks to bound
device memory.

The physics is identical to the CPU code:

* importance-sampled drift + diffusion with D = 1/2 (variance dt per coordinate);
* fixed-population systematic resampling (stochastic reconfiguration);
* branching weight exp[-0.5 (E_L(R) + E_L(R') - 2 E_ref) dt];
* the short-distance K0(2/sqrt r) pair factor matched to a phonon tail, plus the
  Nosanow Gaussian for the crystal.

The short-distance modified Bessel functions are provided by
``cupyx.scipy.special.k0e`` / ``k1e`` which reproduce SciPy's ``kve(0,.)`` /
``kve(1,.)`` to machine precision on this cluster.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

import cupy as cp
import cupyx.scipy.special as csp

from .dmc import DMCResult, DMCSettings
from .geometry import Box
from .trial import TrialWavefunction


@dataclass(frozen=True)
class _GPUTrial:
    """Device-resident trial-function parameters extracted from a CPU trial."""

    lengths: cp.ndarray       # (2,) per-axis box lengths for min-image
    cutoff_length: float      # scalar L used by the Jastrow (min of lengths)
    half_length: float        # L / 2
    match_distance: float
    c3: float
    phase: str
    alpha: float
    sites: cp.ndarray | None  # (N, 2) crystal lattice sites or None
    log_c1: float = 0.0       # short-branch log f2 offset (used by VMC log_psi)
    log_c2: float = 0.0       # long-branch log f2 offset (used by VMC log_psi)
    tail_form: str = "product"  # "product" or "sum" (Astrakharchik) long-range tail
    pot_half_box: bool = False  # True: truncate V at r < L/2 (paper's Eq.(2) scheme)


def _to_gpu_trial(trial: TrialWavefunction) -> _GPUTrial:
    lengths = cp.asarray(np.asarray(trial.box.lengths, dtype=np.float64))
    sites = None
    if trial.phase == "solid":
        assert trial.sites is not None
        sites = cp.asarray(np.asarray(trial.sites, dtype=np.float64))
    return _GPUTrial(
        lengths=lengths,
        cutoff_length=float(trial.pair.box_length),
        half_length=0.5 * float(trial.pair.box_length),
        match_distance=float(trial.pair.match_distance),
        c3=float(trial.pair.c3),
        phase=trial.phase,
        alpha=float(trial.alpha),
        sites=sites,
        log_c1=float(trial.pair.log_c1),
        log_c2=float(trial.pair.log_c2),
        tail_form=str(getattr(trial.pair, "tail_form", "product")),
    )


def _pair_derivatives(r: cp.ndarray, gt: _GPUTrial) -> tuple[cp.ndarray, cp.ndarray]:
    """Elementwise d log f2/dr and d^2 log f2/dr^2 on ``r`` (>0).

    Both the short (K0) and long (phonon-tail) branches are evaluated
    everywhere; the correct branch is selected with ``cp.where`` and inactive
    pairs (r >= L/2) are zeroed by the caller's mask.
    """

    L = gt.cutoff_length
    # Short-distance K0(2/sqrt r) branch.
    z = 2.0 / cp.sqrt(r)
    k0 = csp.k0e(z)
    k1 = csp.k1e(z)
    ratio = k1 / k0
    up_short = ratio * r ** -1.5
    a_z = -1.0 - ratio / z + ratio * ratio
    upp_short = -a_z * r ** -3.0 - 1.5 * ratio * r ** -2.5

    # Long-distance phonon-tail branch (product or Astrakharchik sum form).
    Lr = L - r
    if gt.tail_form == "sum":
        er = cp.exp(-gt.c3 / r)
        elr = cp.exp(-gt.c3 / Lr)
        g = er + elr
        gp = (gt.c3 / r ** 2) * er - (gt.c3 / Lr ** 2) * elr
        gpp = gt.c3 * er * (-2.0 / r ** 3 + gt.c3 / r ** 4) \
            - gt.c3 * elr * (2.0 / Lr ** 3 - gt.c3 / Lr ** 4)
        up_long = gp / g
        upp_long = gpp / g - up_long * up_long
    else:
        up_long = gt.c3 / r ** 2 - gt.c3 / Lr ** 2
        upp_long = -2.0 * gt.c3 / r ** 3 - 2.0 * gt.c3 / Lr ** 3

    is_short = r < gt.match_distance
    up = cp.where(is_short, up_short, up_long)
    upp = cp.where(is_short, upp_short, upp_long)
    return up, upp


def _eval_chunk(pos: cp.ndarray, gt: _GPUTrial) -> tuple[cp.ndarray, cp.ndarray]:
    """Return grad log Psi (B,N,2) and local energy (B,) for a walker chunk.

    Mirrors :func:`dipoles2d.dmc._evaluate_batch` term for term.
    """

    B, N, _ = pos.shape
    d = pos[:, :, None, :] - pos[:, None, :, :]
    d = d - gt.lengths * cp.rint(d / gt.lengths)
    r = cp.linalg.norm(d, axis=-1)                       # (B,N,N)

    eye = cp.eye(N, dtype=bool)[None]                    # (1,N,N)
    r_safe = cp.where(eye, 1.0, r)                       # avoid 1/0 on diagonal

    up_all, upp_all = _pair_derivatives(r_safe, gt)
    # Jastrow active only for off-diagonal pairs inside r < L/2.
    jastrow = (r < gt.half_length) & (~eye)
    up = cp.where(jastrow, up_all, 0.0)
    upp = cp.where(jastrow, upp_all, 0.0)

    coeff = up / r_safe                                  # already 0 where up==0
    gradient = cp.sum(coeff[..., None] * d, axis=2)      # (B,N,2)
    laplacian = cp.sum(upp + coeff, axis=2)              # (B,N)

    # Potential: ALL off-diagonal pairs (no L/2 cutoff, matching CPU) by default;
    # with pot_half_box only pairs r < L/2 (the paper's cut+tail scheme, Eq. (2)).
    off = (~eye) & (r < gt.half_length) if gt.pot_half_box else ~eye
    inv_r3 = cp.where(off, r_safe ** -3.0, 0.0)
    potential = 0.5 * cp.sum(inv_r3, axis=(1, 2))        # (B,)

    if gt.phase == "solid":
        assert gt.sites is not None
        d_site = pos - gt.sites[None]
        d_site = d_site - gt.lengths * cp.rint(d_site / gt.lengths)
        gradient = gradient - 2.0 * gt.alpha * d_site
        laplacian = laplacian - 4.0 * gt.alpha           # per particle (2D)

    kinetic = -0.5 * (cp.sum(laplacian, axis=1) + cp.sum(gradient * gradient, axis=(1, 2)))
    return gradient, kinetic + potential


def _evaluate_walkers(
    walkers: cp.ndarray, gt: _GPUTrial, *, chunk: int
) -> tuple[cp.ndarray, cp.ndarray]:
    n = walkers.shape[0]
    if chunk >= n:
        return _eval_chunk(walkers, gt)
    grads = cp.empty_like(walkers)
    energies = cp.empty(n, dtype=cp.float64)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        g, e = _eval_chunk(walkers[start:stop], gt)
        grads[start:stop] = g
        energies[start:stop] = e
    return grads, energies


def _systematic_resample(probabilities: cp.ndarray, rng) -> cp.ndarray:
    n = probabilities.size
    u = float(rng.random())
    positions = (u + cp.arange(n)) / n
    cdf = cp.cumsum(probabilities)
    return cp.searchsorted(cdf, positions, side="right")


def _initial_walkers(
    gt: _GPUTrial,
    *,
    n_walkers: int,
    n_particles: int,
    rng,
    jitter_fraction: float = 0.1,
) -> cp.ndarray:
    """Generate a starting walker ensemble directly on the GPU.

    Gas: uniform in the cell.  Solid: lattice sites plus Gaussian jitter set by
    the Nosanow width 1/sqrt(2 alpha) (capped to a fraction of the spacing).
    DMC equilibration relaxes the ensemble to Psi_T-importance-sampled f.
    """

    if gt.phase == "gas":
        # Start from a jittered square grid so particles never overlap (a
        # uniform-random start at high density puts pairs on top of each other,
        # giving 1/r^3 spikes that collapse the DMC population to one walker).
        ncol = int(np.ceil(np.sqrt(n_particles)))
        idx = cp.arange(n_particles)
        gx = (idx % ncol).astype(cp.float64)
        gy = (idx // ncol).astype(cp.float64)
        cell = cp.stack([gx / ncol, gy / ncol], axis=1)        # (N,2) in [0,1)
        base = cell[None] * gt.lengths                          # (1,N,2)
        spacing = float(cp.min(gt.lengths)) / ncol
        jitter = jitter_fraction * spacing
        walkers = base + jitter * rng.standard_normal((n_walkers, n_particles, 2))
        walkers = walkers - gt.lengths * cp.floor(walkers / gt.lengths)
        return walkers

    assert gt.sites is not None
    sites = gt.sites[None]                                # (1,N,2)
    width = 1.0 / np.sqrt(2.0 * gt.alpha)
    spacing_cap = jitter_fraction * float(cp.min(gt.lengths)) / np.sqrt(n_particles)
    width = min(width, max(spacing_cap, 1e-6))
    walkers = sites + width * rng.standard_normal((n_walkers, n_particles, 2))
    walkers = walkers - gt.lengths * cp.floor(walkers / gt.lengths)
    return walkers


def run_dmc_gpu(
    trial: TrialWavefunction,
    *,
    density: float,
    phase: str,
    n_particles: int,
    settings: DMCSettings,
    sites=None,
    initial_walkers=None,
    chunk: int | None = None,
    progress_every: int = 0,
    potential_cutoff: str = "none",
) -> DMCResult:
    """GPU port of :func:`dipoles2d.dmc.run_dmc` (same algorithm and output).

    ``potential_cutoff="half_box"`` truncates the 1/r^3 sum at r < L/2 so that the
    analytic tail (integral from L/2, Eq. (2) of the paper) is the exact complement.
    """

    if potential_cutoff not in ("none", "half_box"):
        raise ValueError("potential_cutoff must be 'none' or 'half_box'.")
    if settings.walkers <= 0:
        raise ValueError("settings.walkers must be positive.")
    if settings.steps <= settings.equilibration:
        raise ValueError("DMC steps must exceed equilibration.")
    if settings.block_size <= 0:
        raise ValueError("block_size must be positive.")
    if settings.time_step <= 0.0:
        raise ValueError("time_step must be positive.")

    gt = _to_gpu_trial(trial)
    if potential_cutoff == "half_box":
        gt = replace(gt, pot_half_box=True)
    rng = cp.random.default_rng(settings.seed)

    if chunk is None:
        # Bound device memory: ~ chunk * N^2 * (a few) float64 arrays.
        chunk = max(8, min(settings.walkers, int(8e7 // max(1, n_particles ** 2))))

    if initial_walkers is None:
        walkers = _initial_walkers(
            gt, n_walkers=settings.walkers, n_particles=n_particles, rng=rng
        )
    else:
        walkers = cp.asarray(np.asarray(initial_walkers, dtype=np.float64))
    walkers = walkers - gt.lengths * cp.floor(walkers / gt.lengths)
    if walkers.shape != (settings.walkers, n_particles, 2):
        raise ValueError(
            f"initial_walkers must have shape {(settings.walkers, n_particles, 2)}."
        )

    gradients, local_energies = _evaluate_walkers(walkers, gt, chunk=chunk)
    reference_energy = float(cp.mean(local_energies))

    step_energies: list[float] = []
    block_energies: list[float] = []
    ess_values: list[float] = []

    sqrt_dt = float(np.sqrt(settings.time_step))
    dt = settings.time_step
    for step in range(settings.steps):
        drift = gradients * dt
        if settings.drift_clip is not None:
            norms = cp.linalg.norm(drift, axis=-1, keepdims=True)
            scale = cp.minimum(1.0, settings.drift_clip / cp.maximum(norms, 1e-300))
            drift = drift * scale
        proposals = walkers + drift + sqrt_dt * rng.standard_normal(walkers.shape)
        proposals = proposals - gt.lengths * cp.floor(proposals / gt.lengths)
        proposal_gradients, proposal_energies = _evaluate_walkers(proposals, gt, chunk=chunk)

        log_weights = -0.5 * (local_energies + proposal_energies - 2.0 * reference_energy) * dt
        log_weights = cp.clip(
            log_weights - cp.max(log_weights), -settings.max_log_weight, 0.0
        )
        weights = cp.exp(log_weights)
        probabilities = weights / cp.sum(weights)
        ess_values.append(float(1.0 / cp.sum(probabilities * probabilities)))
        chosen = _systematic_resample(probabilities, rng)

        walkers = proposals[chosen]
        gradients = proposal_gradients[chosen]
        local_energies = proposal_energies[chosen]
        mean_energy = float(cp.mean(local_energies))
        reference_energy = 0.95 * reference_energy + 0.05 * mean_energy

        if step >= settings.equilibration:
            step_energies.append(mean_energy / n_particles)
            if len(step_energies) == settings.block_size:
                block_energies.append(float(np.mean(step_energies)))
                step_energies.clear()

        if progress_every and (step % progress_every == 0):
            print(
                f"  step {step}/{settings.steps} E/N={mean_energy / n_particles:.6g} "
                f"Eref={reference_energy / n_particles:.6g} ess={ess_values[-1]:.0f}",
                flush=True,
            )

    if step_energies:
        block_energies.append(float(np.mean(step_energies)))

    return DMCResult(
        density=density,
        phase=phase,
        n_particles=n_particles,
        settings=settings,
        block_energies=np.asarray(block_energies, dtype=float),
        final_walkers=cp.asnumpy(walkers),
        snapshots=None,
        effective_sample_size=np.asarray(ess_values, dtype=float),
    )
