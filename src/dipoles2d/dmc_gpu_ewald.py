"""GPU DMC with the exact Ewald 1/r^3 potential (no tail correction at all).

Replaces the minimum-image + g2-tail potential of :mod:`dipoles2d.dmc_gpu` by the
generalized 2D Ewald sum (:mod:`dipoles2d.ewald`), which gives the *exact* periodic
1/r^3 energy with no cutoff/tail/cell-shape error.  With a large Ewald parameter
(eta ~ 6/L) the real-space part is a single minimum-image pass (rs=0) and the
reciprocal part is a small G-sum, so the cost is only ~2x the bare potential.

Uses the validated stochastic-reconfiguration loop (same as run_dmc_gpu) for
stability; only the potential term of the local energy is swapped for Ewald.
The result needs NO tail correction (energy_tail_corrected == energy_raw).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erfc as erfc_np
import cupy as cp
from cupyx.scipy.special import erfc

from .dmc import DMCResult, DMCSettings
from .dmc_gpu import (_GPUTrial, _to_gpu_trial, _pair_derivatives,
                      _initial_walkers, _systematic_resample)


@dataclass(frozen=True)
class EwaldParams:
    eta: float
    Gvecs: cp.ndarray     # (nG, 2) nonzero reciprocal vectors
    IG: cp.ndarray        # (nG,)  reciprocal kernel
    self_const: float     # U_G0 + U_self (per configuration, fixed N,A,eta)
    area: float


def make_ewald_params(lengths, n_particles: int, *, eta_scale: float = 6.0,
                      g_shells: int = 8) -> EwaldParams:
    Lx, Ly = float(lengths[0]), float(lengths[1])
    A = Lx * Ly
    eta = eta_scale / min(Lx, Ly)
    ms = np.arange(-g_shells, g_shells + 1)
    mx, my = np.meshgrid(ms, ms, indexing="ij")
    mx = mx.ravel(); my = my.ravel()
    keep = ~((mx == 0) & (my == 0))
    Gx = 2 * np.pi * mx[keep] / Lx
    Gy = 2 * np.pi * my[keep] / Ly
    Gn = np.sqrt(Gx ** 2 + Gy ** 2)
    IG = 2 * eta * np.exp(-(Gn ** 2) / (4 * eta ** 2)) \
        - np.sqrt(np.pi) * Gn * erfc_np(Gn / (2 * eta))
    self_const = (2 * np.sqrt(np.pi) * eta * n_particles ** 2 / A
                  - 2 * n_particles * eta ** 3 / (3 * np.sqrt(np.pi)))
    return EwaldParams(
        eta=eta,
        Gvecs=cp.asarray(np.stack([Gx, Gy], axis=1)),
        IG=cp.asarray(IG),
        self_const=float(self_const),
        area=A,
    )


def _ewald_potential(pos: cp.ndarray, gt: _GPUTrial, ew: EwaldParams) -> cp.ndarray:
    """Exact periodic 1/r^3 energy per configuration (B,)."""
    B, N, _ = pos.shape
    d = pos[:, :, None, :] - pos[:, None, :, :]
    d = d - gt.lengths * cp.rint(d / gt.lengths)            # min-image (rs=0)
    r = cp.linalg.norm(d, axis=-1)
    eye = cp.eye(N, dtype=bool)[None]
    r_safe = cp.where(eye, 1.0, r)
    z = ew.eta * r_safe
    phi = (erfc(z) + (2.0 / np.sqrt(np.pi)) * z * cp.exp(-(z ** 2))) / r_safe ** 3
    u_short = 0.5 * cp.sum(cp.where(eye, 0.0, phi), axis=(1, 2))
    phase = pos @ ew.Gvecs.T                                 # (B,N,nG)
    cosr = cp.sum(cp.cos(phase), axis=1)
    sinr = cp.sum(cp.sin(phase), axis=1)
    u_rec = (np.sqrt(np.pi) / ew.area) * cp.sum(ew.IG[None, :] * (cosr ** 2 + sinr ** 2), axis=1)
    return u_short + u_rec + ew.self_const


def _eval_chunk_ewald(pos: cp.ndarray, gt: _GPUTrial, ew: EwaldParams):
    """grad log Psi (B,N,2) and local energy (B,) with the Ewald potential."""
    B, N, _ = pos.shape
    d = pos[:, :, None, :] - pos[:, None, :, :]
    d = d - gt.lengths * cp.rint(d / gt.lengths)
    r = cp.linalg.norm(d, axis=-1)
    eye = cp.eye(N, dtype=bool)[None]
    r_safe = cp.where(eye, 1.0, r)
    up_all, upp_all = _pair_derivatives(r_safe, gt)
    jastrow = (r < gt.half_length) & (~eye)
    up = cp.where(jastrow, up_all, 0.0)
    upp = cp.where(jastrow, upp_all, 0.0)
    coeff = up / r_safe
    gradient = cp.sum(coeff[..., None] * d, axis=2)
    laplacian = cp.sum(upp + coeff, axis=2)
    if gt.phase == "solid":
        assert gt.sites is not None
        d_site = pos - gt.sites[None]
        d_site = d_site - gt.lengths * cp.rint(d_site / gt.lengths)
        gradient = gradient - 2.0 * gt.alpha * d_site
        laplacian = laplacian - 4.0 * gt.alpha
    kinetic = -0.5 * (cp.sum(laplacian, axis=1) + cp.sum(gradient * gradient, axis=(1, 2)))
    potential = _ewald_potential(pos, gt, ew)
    return gradient, kinetic + potential


def _evaluate(walkers, gt, ew, chunk):
    n = walkers.shape[0]
    if chunk >= n:
        return _eval_chunk_ewald(walkers, gt, ew)
    grads = cp.empty_like(walkers)
    energies = cp.empty(n, dtype=cp.float64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        g, en = _eval_chunk_ewald(walkers[s:e], gt, ew)
        grads[s:e] = g
        energies[s:e] = en
    return grads, energies


def run_dmc_ewald(trial, *, density, phase, n_particles, settings, sites=None,
                  eta_scale=6.0, g_shells=8, chunk=None, progress_every=0) -> DMCResult:
    gt = _to_gpu_trial(trial)
    ew = make_ewald_params(gt.lengths.get() if hasattr(gt.lengths, "get") else gt.lengths,
                           n_particles, eta_scale=eta_scale, g_shells=g_shells)
    rng = cp.random.default_rng(settings.seed)
    if chunk is None:
        chunk = max(8, min(settings.walkers, int(6e7 // max(1, n_particles ** 2))))
    walkers = _initial_walkers(gt, n_walkers=settings.walkers, n_particles=n_particles, rng=rng)
    walkers = walkers - gt.lengths * cp.floor(walkers / gt.lengths)
    gradients, eloc = _evaluate(walkers, gt, ew, chunk)
    ref = float(cp.mean(eloc))
    dt = settings.time_step
    sqrt_dt = float(np.sqrt(dt))
    step_e: list[float] = []
    block_e: list[float] = []
    ess: list[float] = []
    for step in range(settings.steps):
        drift = gradients * dt
        if settings.drift_clip is not None:
            nrm = cp.linalg.norm(drift, axis=-1, keepdims=True)
            drift = drift * cp.minimum(1.0, settings.drift_clip / cp.maximum(nrm, 1e-300))
        prop = walkers + drift + sqrt_dt * rng.standard_normal(walkers.shape)
        prop = prop - gt.lengths * cp.floor(prop / gt.lengths)
        pg, pe = _evaluate(prop, gt, ew, chunk)
        lw = -0.5 * (eloc + pe - 2.0 * ref) * dt
        lw = cp.clip(lw - cp.max(lw), -settings.max_log_weight, 0.0)
        w = cp.exp(lw); p = w / cp.sum(w)
        ess.append(float(1.0 / cp.sum(p * p)))
        chosen = _systematic_resample(p, rng)
        walkers = prop[chosen]; gradients = pg[chosen]; eloc = pe[chosen]
        me = float(cp.mean(eloc)); ref = 0.95 * ref + 0.05 * me
        if step >= settings.equilibration:
            step_e.append(me / n_particles)
            if len(step_e) == settings.block_size:
                block_e.append(float(np.mean(step_e))); step_e.clear()
        if progress_every and step % progress_every == 0:
            print(f"  step {step}/{settings.steps} E/N={me/n_particles:.6g} ess={ess[-1]:.0f}", flush=True)
    if step_e:
        block_e.append(float(np.mean(step_e)))
    return DMCResult(density=density, phase=phase, n_particles=n_particles, settings=settings,
                     block_energies=np.asarray(block_e), final_walkers=cp.asnumpy(walkers),
                     snapshots=None, effective_sample_size=np.asarray(ess))
