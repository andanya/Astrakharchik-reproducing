"""Deterministic GPU-vs-CPU check of gradients and local energies.

Feeds identical walker configurations to the CPU ``_evaluate_batch`` and the GPU
``_eval_chunk`` and reports the maximum relative discrepancy.  This isolates the
physics kernel from RNG differences in the DMC loop.
"""

import numpy as np
import cupy as cp

from dipoles2d.config import system_from_config, trial_from_config
from dipoles2d.dmc import _evaluate_batch
from dipoles2d.dmc_gpu import _to_gpu_trial, _eval_chunk


def check(config: dict, n_walkers: int = 12, seed: int = 0) -> None:
    box, lattice, n_particles = system_from_config(config)
    trial = trial_from_config(config)
    rng = np.random.default_rng(seed)

    if config["phase"] == "gas":
        walkers = rng.random((n_walkers, n_particles, 2)) * box.lengths
    else:
        sites = lattice.sites
        walkers = sites[None] + 0.03 * rng.standard_normal((n_walkers, n_particles, 2))
    walkers = np.mod(walkers, box.lengths)

    g_cpu, e_cpu = _evaluate_batch(trial, walkers)
    gt = _to_gpu_trial(trial)
    g_gpu, e_gpu = _eval_chunk(cp.asarray(walkers), gt)
    g_gpu = cp.asnumpy(g_gpu)
    e_gpu = cp.asnumpy(e_gpu)

    e_rel = np.max(np.abs(e_gpu - e_cpu) / np.maximum(np.abs(e_cpu), 1e-12))
    g_rel = np.max(np.abs(g_gpu - g_cpu) / np.maximum(np.abs(g_cpu), 1e-12))
    print(
        f"  phase={config['phase']:5s} N={n_particles:4d} "
        f"L={float(np.min(box.lengths)):.4g} "
        f"E_L max rel err={e_rel:.3e}  grad max rel err={g_rel:.3e}"
    )
    print(f"    sample E_L cpu={e_cpu[:3]}  gpu={e_gpu[:3]}")
    assert e_rel < 1e-9, "energy mismatch too large"
    assert g_rel < 1e-9, "gradient mismatch too large"


if __name__ == "__main__":
    gas = {
        "phase": "gas",
        "density": 256.0,
        "n_particles": 64,
        "trial": {"match_distance_fraction": 0.25},
    }
    solid = {
        "phase": "solid",
        "density": 256.0,
        "lattice_shape": [8, 8],
        "trial": {"match_distance_fraction": 0.25},
    }
    print("Validating GPU kernel against CPU _evaluate_batch:")
    check(gas)
    check(solid)
    # A higher density / different size to exercise the long-range branch.
    check({**gas, "density": 96.0, "n_particles": 144})
    check({**solid, "density": 512.0, "lattice_shape": [12, 12]})
    print("ALL CHECKS PASSED")
