"""GPU variational Monte Carlo and trial-function optimization (CuPy).

This implements the paper's variational step: for each density (and system size)
the guiding wave function is optimized by **minimizing the VMC energy** over its
free parameters,

* gas:     the Jastrow matching point ``Rmatch`` (as a fraction of L);
* crystal: ``Rmatch`` *and* the Nosanow Gaussian width ``alpha``.

VMC here samples ``|Psi_T|^2`` with whole-configuration Metropolis moves (a step
size auto-tuned to ~50% acceptance) and averages the local energy ``E_L``.  The
local energy and the Jastrow constants are taken from the exact same trial used
by the DMC engine (:mod:`dipoles2d.dmc_gpu`), so the optimized parameters feed
straight into production DMC.

The optimizer is a parameter scan that returns the lowest-energy point — the
standard way the Astrakharchik trial is optimized; the PRL does not specify an
algorithm, and a scan is robust against the shallow, slightly noisy VMC minimum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import cupy as cp
import cupyx.scipy.special as csp

from .config import system_from_config
from .dmc_gpu import _GPUTrial, _to_gpu_trial, _eval_chunk, _initial_walkers
from .geometry import Box, Lattice
from .trial import make_trial


# --------------------------------------------------------------------------- #
#  log Psi_T for a batch of walkers (needed for the Metropolis accept ratio).
# --------------------------------------------------------------------------- #
def _pair_logvalue(r: cp.ndarray, gt: _GPUTrial) -> cp.ndarray:
    """Elementwise log f2(r) on r>0 (caller masks inactive / diagonal pairs)."""

    L = gt.cutoff_length
    z = 2.0 / cp.sqrt(r)
    short_log = cp.log(csp.k0e(z)) - z           # log K0(2/sqrt r), underflow-safe
    log_short = gt.log_c1 + short_log
    if gt.tail_form == "sum":
        log_long = gt.log_c2 + cp.log(cp.exp(-gt.c3 / r) + cp.exp(-gt.c3 / (L - r)))
    else:
        log_long = gt.log_c2 - gt.c3 / r - gt.c3 / (L - r)
    return cp.where(r < gt.match_distance, log_short, log_long)


def _log_psi(pos: cp.ndarray, gt: _GPUTrial) -> cp.ndarray:
    """Return log Psi_T (B,) for a chunk of walkers ``pos`` (B,N,2)."""

    B, N, _ = pos.shape
    d = pos[:, :, None, :] - pos[:, None, :, :]
    d = d - gt.lengths * cp.rint(d / gt.lengths)
    r = cp.linalg.norm(d, axis=-1)
    eye = cp.eye(N, dtype=bool)[None]
    r_safe = cp.where(eye, 1.0, r)
    active = (r < gt.half_length) & (~eye)
    lv = cp.where(active, _pair_logvalue(r_safe, gt), 0.0)
    # log f2 is symmetric, so sum over unordered pairs = 1/2 sum over off-diagonal.
    log_psi = 0.5 * cp.sum(lv, axis=(1, 2))
    if gt.phase == "solid":
        assert gt.sites is not None
        d_site = pos - gt.sites[None]
        d_site = d_site - gt.lengths * cp.rint(d_site / gt.lengths)
        log_psi = log_psi - gt.alpha * cp.sum(d_site * d_site, axis=(1, 2))
    return log_psi


@dataclass(frozen=True)
class VMCEnergy:
    energy_per_particle: float
    stderr: float
    acceptance: float


def vmc_energy_gpu(
    gt: _GPUTrial,
    *,
    n_particles: int,
    walkers: int = 512,
    sweeps: int = 1500,
    burn_in: int = 500,
    measure_every: int = 5,
    seed: int = 12345,
    step0: float | None = None,
) -> VMCEnergy:
    """Whole-configuration Metropolis VMC; returns <E_L>/N, its error and accept."""

    rng = cp.random.default_rng(seed)
    pos = _initial_walkers(gt, n_walkers=walkers, n_particles=n_particles, rng=rng)
    log_psi = _log_psi(pos, gt)

    # Step size: a fraction of the mean spacing, shrunk for whole-config moves,
    # then auto-tuned during burn-in toward ~50% acceptance.
    area = float(gt.lengths[0] * gt.lengths[1])
    mean_spacing = float(np.sqrt(area / n_particles))
    step = step0 if step0 is not None else 0.4 * mean_spacing / np.sqrt(n_particles)

    block_means: list[float] = []
    acc_running = 0.5
    for sweep in range(sweeps):
        prop = pos + step * rng.standard_normal(pos.shape)
        prop = prop - gt.lengths * cp.floor(prop / gt.lengths)
        log_psi_prop = _log_psi(prop, gt)
        accept = cp.log(rng.random(walkers)) < 2.0 * (log_psi_prop - log_psi)
        a = accept[:, None, None]
        pos = cp.where(a, prop, pos)
        log_psi = cp.where(accept, log_psi_prop, log_psi)

        acc = float(cp.mean(accept))
        if sweep < burn_in:
            # Robbins-Monro-ish step adaptation toward 50% acceptance.
            step *= float(np.exp(0.1 * (acc - 0.5)))
        else:
            acc_running = 0.99 * acc_running + 0.01 * acc
            if (sweep - burn_in) % measure_every == 0:
                _, e_local = _eval_chunk(pos, gt)
                block_means.append(float(cp.mean(e_local)) / n_particles)

    vals = np.asarray(block_means, dtype=float)
    if vals.size < 2:
        return VMCEnergy(float(vals.mean()) if vals.size else float("nan"),
                         float("nan"), acc_running)
    return VMCEnergy(float(vals.mean()),
                     float(vals.std(ddof=1) / np.sqrt(vals.size)),
                     acc_running)


# --------------------------------------------------------------------------- #
#  Parameter-scan optimizer.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OptResult:
    match_distance_fraction: float
    alpha: float
    vmc_energy_per_particle: float
    vmc_stderr: float
    scan: list[dict]


def optimize_trial_gpu(
    *,
    phase: str,
    box: Box,
    lattice: Lattice | None,
    n_particles: int,
    density: float,
    rmatch_fractions,
    alpha_coeffs,
    vmc_kwargs: dict,
    tail_form: str = "product",
) -> OptResult:
    """Scan (Rmatch[, alpha]) and return the variational-energy minimizer.

    ``alpha = alpha_coeff / spacing^2`` for the solid (alpha_coeff is the
    dimensionless Nosanow strength; the package default corresponds to 2.0).
    The gas ignores ``alpha_coeffs``.
    """

    sites = lattice.sites if lattice is not None else None
    spacing = lattice.spacing if lattice is not None else 1.0

    scan: list[dict] = []
    best = None
    coeffs = [0.0] if phase == "gas" else list(alpha_coeffs)
    for frac in rmatch_fractions:
        for coeff in coeffs:
            alpha = 0.0 if phase == "gas" else float(coeff) / spacing**2
            trial = make_trial(
                phase=phase, box=box, match_distance_fraction=float(frac),
                alpha=alpha, sites=sites, tail_form=tail_form,
            )
            gt = _to_gpu_trial(trial)
            res = vmc_energy_gpu(gt, n_particles=n_particles, **vmc_kwargs)
            row = {
                "match_distance_fraction": float(frac),
                "alpha_coeff": float(coeff),
                "alpha": alpha,
                "vmc_energy_per_particle": res.energy_per_particle,
                "vmc_stderr": res.stderr,
                "acceptance": res.acceptance,
            }
            scan.append(row)
            if (best is None) or (
                np.isfinite(res.energy_per_particle)
                and res.energy_per_particle < best["vmc_energy_per_particle"]
            ):
                best = row

    assert best is not None
    return OptResult(
        match_distance_fraction=best["match_distance_fraction"],
        alpha=best["alpha"],
        vmc_energy_per_particle=best["vmc_energy_per_particle"],
        vmc_stderr=best["vmc_stderr"],
        scan=scan,
    )


def optimize_from_config(config: dict) -> OptResult:
    """Run the optimization described by a varopt config's ``varopt`` block."""

    box, lattice, n_particles = system_from_config(config)
    vo = dict(config.get("varopt", {}))
    rmatch_fractions = vo.get("rmatch_fractions", [0.2, 0.25, 0.3, 0.35])
    alpha_coeffs = vo.get("alpha_coeffs", [2.0, 4.0, 8.0, 16.0, 32.0])
    vmc_kwargs = dict(vo.get("vmc", {}))
    tail_form = str(vo.get("tail_form", config.get("trial", {}).get("tail_form", "product")))
    return optimize_trial_gpu(
        phase=str(config["phase"]),
        box=box,
        lattice=lattice,
        n_particles=n_particles,
        density=float(config["density"]),
        rmatch_fractions=rmatch_fractions,
        alpha_coeffs=alpha_coeffs,
        vmc_kwargs=vmc_kwargs,
        tail_form=tail_form,
    )
