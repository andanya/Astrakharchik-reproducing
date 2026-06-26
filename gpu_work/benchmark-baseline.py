"""Timestep-convergence and throughput study on the GPU.

For a representative gas point near the expected transition we sweep the DMC
time step, report the equilibrated E/N and the GPU throughput (steps/s) so the
production grid can be sized to finish inside the wall-clock budget.
"""

import sys
import time

import numpy as np

from dipoles2d.config import system_from_config, trial_from_config
from dipoles2d.dmc import DMCSettings
from dipoles2d.dmc_gpu import run_dmc_gpu


def run_point(phase, density, size_key, size_val, dt, walkers, steps, eq, seed=2024):
    config = {"phase": phase, "density": float(density),
              "trial": {"match_distance_fraction": 0.25}}
    config[size_key] = size_val
    box, lattice, n_particles = system_from_config(config)
    trial = trial_from_config(config)
    settings = DMCSettings(
        walkers=walkers, steps=steps, equilibration=eq,
        block_size=max(10, (steps - eq) // 20), time_step=dt, seed=seed,
        max_log_weight=35.0,
    )
    t0 = time.time()
    res = run_dmc_gpu(trial, density=float(density), phase=phase,
                      n_particles=n_particles, settings=settings,
                      sites=lattice.sites if lattice is not None else None)
    dt_wall = time.time() - t0
    e = res.energy_mean
    err = res.energy_stderr
    rate = steps / dt_wall
    print(f"  {phase:5s} x={density:<5g} N={n_particles:<4d} dt={dt:.1e} "
          f"W={walkers} steps={steps}: E/N={e:.5g} +/- {err:.3g} "
          f"ess_min={np.min(res.effective_sample_size):.0f} "
          f"| {dt_wall:.1f}s ({rate:.0f} steps/s)", flush=True)
    return e, err, rate


if __name__ == "__main__":
    print("=== Timestep convergence: gas x=256 N=64, W=1024 ===")
    for dt in (1e-6, 3e-6, 1e-5, 3e-5):
        run_point("gas", 256, "n_particles", 64, dt, 1024, 6000, 3000)

    print("=== Solid x=256 N=64 (8x8) ===")
    for dt in (3e-6, 1e-5):
        run_point("solid", 256, "lattice_shape", [8, 8], dt, 1024, 6000, 3000)

    print("=== Throughput vs N (gas, dt=1e-5, W=2048, 1500 steps) ===")
    for N in (64, 144, 256, 400):
        run_point("gas", 256, "n_particles", N, 1e-5, 2048, 1500, 500)
