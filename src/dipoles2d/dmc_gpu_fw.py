"""Branching DMC with FORWARD-WALKING pure estimator for g2(r) (GPU).

The mixed g2 from a DMC walker population is biased by the guiding function.  The
*pure* ground-state g2 is recovered by forward (future) walking: an observable
measured at imaginary time tau is weighted by the number of descendants the
walker has after a projection time T (descendant count ~ Phi_0/Psi_T).  We tag
the population every T_fw steps, carry an ancestor id through the branching, and
after T_fw steps weight each tagged configuration's per-walker g2 by its
descendant count (Casulleras-Boronat scheme).  The pure g2 then feeds the
long-range tail (Eq. 2), which is what the unstable extrapolated-g2 run got too
noisy to do.

Energy uses the (already exact) mixed estimator.  Same branching propagation as
:mod:`dipoles2d.dmc_gpu_std` (no accept/reject).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import cupy as cp

from .dmc import DMCSettings
from .dmc_gpu import _to_gpu_trial, _evaluate_walkers, _initial_walkers
from .dmc_gpu_std import _ideal_pair_hist, _g2_from_hist, _tail_from_g2
from .stats import mean_and_stderr


@dataclass
class FwResult:
    density: float
    phase: str
    n_particles: int
    settings: DMCSettings
    block_energies: np.ndarray
    final_walkers: np.ndarray
    population: np.ndarray
    g2_tail_per_particle: float
    g2_r: np.ndarray
    g2_pure: np.ndarray

    @property
    def energy_mean(self):
        return mean_and_stderr(self.block_energies)[0]

    @property
    def energy_stderr(self):
        return mean_and_stderr(self.block_energies)[1]


def _per_walker_hist(pos, gt, edges, chunk):
    """(W, nbins) raw min-image pair-distance counts per walker."""
    W, N, _ = pos.shape
    nb = edges.shape[0] - 1
    iu = cp.triu_indices(N, 1)
    out = cp.zeros((W, nb), dtype=cp.float64)
    for s in range(0, W, chunk):
        e = min(s + chunk, W)
        p = pos[s:e]
        B = p.shape[0]
        d = p[:, :, None, :] - p[:, None, :, :]
        d = d - gt.lengths * cp.rint(d / gt.lengths)
        r = cp.linalg.norm(d, axis=-1)[:, iu[0], iu[1]]      # (B, npairs)
        idx = cp.clip(cp.digitize(r, edges) - 1, 0, nb - 1)
        wid = (cp.arange(B)[:, None] * nb + idx).ravel()
        out[s:e] = cp.bincount(wid, minlength=B * nb).reshape(B, nb).astype(cp.float64)
    return out


def run_dmc_fw(trial, *, density, phase, n_particles, settings, sites=None,
               target_walkers=None, chunk=None, progress_every=0,
               g2_bins=200, ideal_points=4000, fw_steps=60, pop_feedback=0.10):
    gt = _to_gpu_trial(trial)
    rng = cp.random.default_rng(settings.seed)
    Wt = int(target_walkers or settings.walkers)
    Wmax, Wmin = 4 * Wt, max(16, Wt // 4)
    dt = float(settings.time_step); sqrt_dt = float(np.sqrt(dt))
    if chunk is None:
        chunk = max(8, min(Wmax, int(6e7 // max(1, n_particles ** 2))))

    walkers = _initial_walkers(gt, n_walkers=Wt, n_particles=n_particles, rng=rng)
    grad, eloc = _evaluate_walkers(walkers, gt, chunk=chunk)
    ref = float(cp.mean(eloc)); E_T = ref

    Lx, Ly = float(gt.lengths[0]), float(gt.lengths[1])
    half_L = 0.5 * min(Lx, Ly); r_max = 0.5 * float(np.sqrt(Lx ** 2 + Ly ** 2))
    edges = cp.linspace(0.0, r_max, g2_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:]); dr = r_max / g2_bins

    # forward-walking accumulators
    g2_num = cp.zeros(g2_bins, dtype=cp.float64); g2_den = 0.0
    ancestor = cp.arange(Wt); tagged = None; tag_W = 0; fw = 0

    step_e, block_e, population = [], [], []
    for step in range(settings.steps):
        drift = grad * dt
        if settings.drift_clip is not None:
            nrm = cp.linalg.norm(drift, axis=-1, keepdims=True)
            drift = drift * cp.minimum(1.0, settings.drift_clip / cp.maximum(nrm, 1e-300))
        walkers = walkers + drift + sqrt_dt * rng.standard_normal(walkers.shape)
        walkers = walkers - gt.lengths * cp.floor(walkers / gt.lengths)
        new_grad, new_eloc = _evaluate_walkers(walkers, gt, chunk=chunk)
        s = cp.clip(-(0.5 * (eloc + new_eloc) - E_T) * dt, -0.5, 0.5)
        mult = cp.clip(cp.floor(cp.exp(s) + rng.random(s.shape[0])).astype(cp.int32), 0, 3)
        walkers = cp.repeat(walkers, mult, axis=0)
        grad = cp.repeat(new_grad, mult, axis=0)
        eloc = cp.repeat(new_eloc, mult, axis=0)
        ancestor = cp.repeat(ancestor, mult, axis=0)
        pop = walkers.shape[0]
        if pop > Wmax:
            keep = cp.argsort(rng.random(pop))[:Wmax]
            walkers, grad, eloc, ancestor, pop = walkers[keep], grad[keep], eloc[keep], ancestor[keep], Wmax
        elif pop < Wmin:
            idx = cp.concatenate([cp.arange(pop), rng.integers(0, pop, Wmin - pop)])
            walkers, grad, eloc, ancestor, pop = walkers[idx], grad[idx], eloc[idx], ancestor[idx], Wmin

        mean_e = float(cp.mean(eloc)); ref = 0.95 * ref + 0.05 * mean_e
        E_T = ref - pop_feedback / dt * float(np.log(pop / Wt))

        if step >= settings.equilibration:
            step_e.append(mean_e / n_particles); population.append(pop)
            if len(step_e) == settings.block_size:
                block_e.append(float(np.mean(step_e))); step_e.clear()
            # forward-walking: tag, then collect after fw_steps
            if fw == 0:
                tagged = _per_walker_hist(walkers, gt, edges, chunk)   # (W, nb)
                tag_W = walkers.shape[0]; ancestor = cp.arange(tag_W)
            fw += 1
            if fw == fw_steps:
                w = cp.bincount(ancestor, minlength=tag_W).astype(cp.float64)  # descendants
                g2_num += cp.sum(tagged * w[:, None], axis=0)
                g2_den += float(cp.sum(w)); fw = 0

        if progress_every and step % progress_every == 0:
            print(f"  step {step}/{settings.steps} E/N={mean_e/n_particles:.6g} pop={pop}", flush=True)

    if step_e:
        block_e.append(float(np.mean(step_e)))

    ideal = _ideal_pair_hist(gt, ideal_points, edges, rng)
    g2_pure = _g2_from_hist(g2_num if g2_den > 0 else cp.ones(g2_bins), ideal)
    g2_tail = _tail_from_g2(g2_pure, centers, dr, density, half_L, r_max)
    return FwResult(density=density, phase=phase, n_particles=n_particles, settings=settings,
                    block_energies=np.asarray(block_e), final_walkers=cp.asnumpy(walkers),
                    population=np.asarray(population, dtype=int),
                    g2_tail_per_particle=g2_tail, g2_r=cp.asnumpy(centers),
                    g2_pure=cp.asnumpy(g2_pure))
