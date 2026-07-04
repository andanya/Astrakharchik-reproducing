"""Standard branching diffusion Monte Carlo on the GPU (Boronat-Casulleras style)
+ pure (extrapolated) g2(r) tail correction.

This matches the Astrakharchik / Boronat-Casulleras DMC [Phys. Rev. B 49, 8920
(1994)] more closely than the fixed-population stochastic-reconfiguration scheme
in :func:`dipoles2d.dmc_gpu.run_dmc_gpu`:

* importance-sampled drift + diffusion (the drift is softened by an Umrigar-style
  cutoff so the singular drift near coalescence cannot blow up a walker);
* **branching** (birth/death): each walker spawns ``floor(w + xi)`` copies with the
  second-order symmetric weight ``w = exp[-(1/2)(E_L(R)+E_L(R')) - E_T) dt]`` so the
  population *fluctuates* (no Metropolis accept/reject -- B-C does not use one);
* gentle **population control** via feedback on E_T toward a target;
* energy = mixed estimator (exact for the ground-state eigenvalue);
* the long-range **tail** uses the PURE (extrapolated) pair distribution
  ``g2_pure = 2 g2_mixed(DMC) - g2_VMC`` (Eq. 2 of the paper).

No dt->0 extrapolation is performed here (deliberately deferred).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import cupy as cp

from .dmc import DMCSettings
from .dmc_gpu import _to_gpu_trial, _eval_chunk, _evaluate_walkers, _initial_walkers
from .vmc_gpu import _log_psi
from .stats import mean_and_stderr


@dataclass
class StdResult:
    density: float
    phase: str
    n_particles: int
    settings: DMCSettings
    block_energies: np.ndarray
    final_walkers: np.ndarray
    population: np.ndarray
    g2_tail_per_particle: float
    g2_r: np.ndarray
    g2_mixed: np.ndarray
    g2_vmc: np.ndarray
    g2_pure: np.ndarray

    @property
    def energy_mean(self) -> float:
        return mean_and_stderr(self.block_energies)[0]

    @property
    def energy_stderr(self) -> float:
        return mean_and_stderr(self.block_energies)[1]


def _drift_cutoff(grad: cp.ndarray, dt: float) -> cp.ndarray:
    """Umrigar-style smooth cap: the drift displacement V*dt is limited so that
    each particle never moves much further than the diffusion scale sqrt(dt)."""
    v2 = cp.sum(grad * grad, axis=-1, keepdims=True)        # |V|^2 per particle
    a = 1.0
    scale = cp.where(v2 > 0,
                     (-1.0 + cp.sqrt(1.0 + 2.0 * a * v2 * dt)) / (a * v2 * dt),
                     1.0)
    return grad * scale


def _accumulate_pair_hist(pos: cp.ndarray, gt, edges: cp.ndarray, hist: cp.ndarray,
                          chunk: int) -> None:
    N = pos.shape[1]
    iu = cp.triu_indices(N, 1)
    for s in range(0, pos.shape[0], chunk):
        p = pos[s:s + chunk]
        d = p[:, :, None, :] - p[:, None, :, :]
        d = d - gt.lengths * cp.rint(d / gt.lengths)
        r = cp.linalg.norm(d, axis=-1)
        hist += cp.histogram(r[:, iu[0], iu[1]].ravel(), bins=edges)[0]


def _ideal_pair_hist(gt, n_points: int, edges: cp.ndarray, rng) -> cp.ndarray:
    pts = rng.random((n_points, 2)) * gt.lengths
    d = pts[:, None, :] - pts[None, :, :]
    d = d - gt.lengths * cp.rint(d / gt.lengths)
    r = cp.linalg.norm(d, axis=-1)
    iu = cp.triu_indices(n_points, 1)
    return cp.histogram(r[iu[0], iu[1]], bins=edges)[0].astype(cp.float64)


def _g2_from_hist(hist, ideal_hist):
    Pm = hist / cp.sum(hist)
    Pi = ideal_hist / cp.sum(ideal_hist)
    return cp.where(Pi > 0, Pm / Pi, 1.0)


def _tail_from_g2(g2, centers, dr, density, half_L, r_max):
    """E_tail/N = pi n [ int_{L/2}^{rmax} g2(r)/r^2 dr + 1/rmax ]."""
    mask = centers >= half_L
    integ = float(cp.sum(cp.where(mask, g2 / centers ** 2, 0.0)) * dr)
    return float(np.pi * density * (integ + 1.0 / r_max))


def _vmc_g2(gt, n_particles, edges, *, walkers, sweeps, burn_in, measure_every,
            seed, chunk):
    """Accumulate g2 from a |Psi_T|^2 VMC chain (for the pure/extrapolated tail)."""
    rng = cp.random.default_rng(seed)
    pos = _initial_walkers(gt, n_walkers=walkers, n_particles=n_particles, rng=rng)
    lnpsi = _log_psi(pos, gt)
    area = float(gt.lengths[0] * gt.lengths[1])
    step = 0.4 * float(np.sqrt(area / n_particles)) / np.sqrt(n_particles)
    hist = cp.zeros(edges.shape[0] - 1, dtype=cp.float64)
    for sw in range(sweeps):
        prop = pos + step * rng.standard_normal(pos.shape)
        prop = prop - gt.lengths * cp.floor(prop / gt.lengths)
        lp = _log_psi(prop, gt)
        acc = cp.log(rng.random(walkers)) < 2.0 * (lp - lnpsi)
        pos = cp.where(acc[:, None, None], prop, pos)
        lnpsi = cp.where(acc, lp, lnpsi)
        a = float(cp.mean(acc))
        if sw < burn_in:
            step *= float(np.exp(0.1 * (a - 0.5)))
        elif (sw - burn_in) % measure_every == 0:
            _accumulate_pair_hist(pos, gt, edges, hist, chunk)
    return hist


def run_dmc_std(
    trial,
    *,
    density: float,
    phase: str,
    n_particles: int,
    settings: DMCSettings,
    sites=None,
    target_walkers: int | None = None,
    chunk: int | None = None,
    progress_every: int = 0,
    g2_bins: int = 200,
    ideal_points: int = 3000,
    g2_every: int = 5,
    pop_feedback: float = 0.10,
    vmc_g2_kwargs: dict | None = None,
    potential_cutoff: str = "none",
) -> StdResult:
    if potential_cutoff not in ("none", "half_box"):
        raise ValueError("potential_cutoff must be 'none' or 'half_box'.")
    gt = _to_gpu_trial(trial)
    if potential_cutoff == "half_box":
        gt = replace(gt, pot_half_box=True)
    rng = cp.random.default_rng(settings.seed)
    Wt = int(target_walkers or settings.walkers)
    Wmax, Wmin = 4 * Wt, max(16, Wt // 4)
    dt = float(settings.time_step)
    sqrt_dt = float(np.sqrt(dt))
    if chunk is None:
        chunk = max(8, min(Wmax, int(8e7 // max(1, n_particles ** 2))))

    walkers = _initial_walkers(gt, n_walkers=Wt, n_particles=n_particles, rng=rng)
    grad, eloc = _evaluate_walkers(walkers, gt, chunk=chunk)
    ref = float(cp.mean(eloc))
    E_T = ref

    Lx, Ly = float(gt.lengths[0]), float(gt.lengths[1])
    half_L = 0.5 * min(Lx, Ly)
    r_max = 0.5 * float(np.sqrt(Lx ** 2 + Ly ** 2))
    edges = cp.linspace(0.0, r_max, g2_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    dr = r_max / g2_bins
    hist = cp.zeros(g2_bins, dtype=cp.float64)

    step_energies: list[float] = []
    block_energies: list[float] = []
    population: list[int] = []

    for step in range(settings.steps):
        drift = _drift_cutoff(grad, dt) * dt
        chi = sqrt_dt * rng.standard_normal(walkers.shape)
        walkers = walkers + drift + chi                       # always accept (B-C)
        walkers = walkers - gt.lengths * cp.floor(walkers / gt.lengths)
        new_grad, new_eloc = _evaluate_walkers(walkers, gt, chunk=chunk)

        # second-order symmetric branching weight
        s = -(0.5 * (eloc + new_eloc) - E_T) * dt
        s = cp.clip(s, -0.5, 0.5)
        mult = cp.floor(cp.exp(s) + rng.random(s.shape[0])).astype(cp.int32)
        mult = cp.clip(mult, 0, 3)

        walkers = cp.repeat(walkers, mult, axis=0)
        grad = cp.repeat(new_grad, mult, axis=0)
        eloc = cp.repeat(new_eloc, mult, axis=0)
        pop = walkers.shape[0]
        if pop > Wmax:
            keep = cp.argsort(rng.random(pop))[:Wmax]
            walkers, grad, eloc, pop = walkers[keep], grad[keep], eloc[keep], Wmax
        elif pop < Wmin:
            idx = cp.concatenate([cp.arange(pop), rng.integers(0, pop, Wmin - pop)])
            walkers, grad, eloc, pop = walkers[idx], grad[idx], eloc[idx], Wmin

        mean_e = float(cp.mean(eloc))
        ref = 0.95 * ref + 0.05 * mean_e
        E_T = ref - pop_feedback / dt * float(np.log(pop / Wt))

        if step >= settings.equilibration:
            step_energies.append(mean_e / n_particles)
            population.append(pop)
            if len(step_energies) == settings.block_size:
                block_energies.append(float(np.mean(step_energies)))
                step_energies.clear()
            if (step - settings.equilibration) % g2_every == 0:
                _accumulate_pair_hist(walkers, gt, edges, hist, chunk)

        if progress_every and step % progress_every == 0:
            print(f"  step {step}/{settings.steps} E/N={mean_e / n_particles:.6g} "
                  f"E_T/N={E_T / n_particles:.6g} pop={pop}", flush=True)

    if step_energies:
        block_energies.append(float(np.mean(step_energies)))

    # ---- pure (extrapolated) g2 tail: g2_pure = 2 g2_mixed - g2_vmc ----
    ideal_hist = _ideal_pair_hist(gt, ideal_points, edges, rng)
    g2_mixed = _g2_from_hist(hist, ideal_hist)
    vk = {"walkers": 512, "sweeps": 1500, "burn_in": 400, "measure_every": 5,
          "seed": settings.seed + 1, "chunk": chunk}
    if vmc_g2_kwargs:
        vk.update(vmc_g2_kwargs)
    vmc_hist = _vmc_g2(gt, n_particles, edges, **vk)
    g2_vmc = _g2_from_hist(vmc_hist, ideal_hist)
    g2_pure = 2.0 * g2_mixed - g2_vmc
    g2_tail = _tail_from_g2(g2_pure, centers, dr, density, half_L, r_max)

    return StdResult(
        density=density, phase=phase, n_particles=n_particles, settings=settings,
        block_energies=np.asarray(block_energies, dtype=float),
        final_walkers=cp.asnumpy(walkers),
        population=np.asarray(population, dtype=int),
        g2_tail_per_particle=g2_tail,
        g2_r=cp.asnumpy(centers),
        g2_mixed=cp.asnumpy(g2_mixed),
        g2_vmc=cp.asnumpy(g2_vmc),
        g2_pure=cp.asnumpy(g2_pure),
    )
