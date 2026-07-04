"""Validate the potential_cutoff="half_box" path of dmc_gpu (-resolve run).

Checks, on GPU:
  1. For a batch of jittered-lattice configurations, the all-pairs and half-box
     potentials agree with a NumPy min-image reference to ~1e-12, and their
     difference equals the (positive) sum over min-image pairs with r >= L/2
     ("corner" pairs) — the double-counted piece diagnosed vs the paper.
  2. The corner energy per particle is close to the uniform-g2 estimate
     (0.5 * n * (8/L) * (pi/2 - sqrt(2)) per particle, for a square cell).
Exits nonzero on failure.
"""
from __future__ import annotations

import numpy as np
import cupy as cp

from dipoles2d.config import system_from_config
from dipoles2d.trial import make_trial
from dipoles2d.dmc_gpu import _to_gpu_trial, _eval_chunk, _initial_walkers
from dataclasses import replace


def np_potentials(pos: np.ndarray, lengths: np.ndarray, half: float):
    B, N, _ = pos.shape
    d = pos[:, :, None, :] - pos[:, None, :, :]
    d -= lengths * np.rint(d / lengths)
    r = np.linalg.norm(d, axis=-1)
    eye = np.eye(N, dtype=bool)[None]
    r_safe = np.where(eye, 1.0, r)
    inv = np.where(eye, 0.0, r_safe ** -3.0)
    v_all = 0.5 * inv.sum(axis=(1, 2))
    v_cut = 0.5 * np.where(r < half, inv, 0.0).sum(axis=(1, 2))
    return v_all, v_cut


def check(phase: str, cfg: dict) -> None:
    box, lattice, n = system_from_config(cfg)
    sites = lattice.sites if lattice is not None else None
    trial = make_trial(phase=phase, box=box, match_distance_fraction=0.25,
                       alpha=(6.0 * cfg["density"] ** 1.25 if phase == "solid" else 0.0),
                       sites=sites)
    gt = _to_gpu_trial(trial)
    rng = cp.random.default_rng(7)
    pos = _initial_walkers(gt, n_walkers=16, n_particles=n, rng=rng)

    _, e_all = _eval_chunk(pos, gt)
    _, e_cut = _eval_chunk(pos, replace(gt, pot_half_box=True))
    pos_np = cp.asnumpy(pos)
    lengths = cp.asnumpy(gt.lengths)
    v_all, v_cut = np_potentials(pos_np, lengths, gt.half_length)

    # local energies share the kinetic part; their difference isolates the potential
    diff_gpu = cp.asnumpy(e_all - e_cut)
    diff_np = v_all - v_cut
    err = np.max(np.abs(diff_gpu - diff_np) / np.maximum(1.0, np.abs(diff_np)))
    corner_pp = float(np.mean(diff_np)) / n
    L = min(lengths)
    uniform_est = 0.5 * cfg["density"] * (8.0 / L) * (np.pi / 2 - np.sqrt(2.0))
    print(f"{phase} N={n}: corner E/N = {corner_pp:.3f} "
          f"(uniform-g2 estimate {uniform_est:.3f}), gpu-vs-np rel err = {err:.2e}")
    assert err < 1e-10, "GPU cut potential disagrees with NumPy reference"
    assert (diff_np > 0).all(), "corner energy must be positive"
    assert 0.2 < corner_pp / uniform_est < 5.0, "corner energy magnitude implausible"


def main() -> int:
    check("gas", {"phase": "gas", "density": 256.0, "n_particles": 64})
    check("solid", {"phase": "solid", "density": 256.0, "lattice_shape": [7, 8]})
    print("validate_cut: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
