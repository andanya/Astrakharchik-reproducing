"""Validate the GPU VMC machinery used by the -varopt optimization.

(1) Deterministic: GPU ``_log_psi`` vs CPU ``TrialWavefunction.log_value`` on
    identical configurations (catches bugs in the Jastrow log-value).
(2) Statistical: GPU whole-config Metropolis VMC energy vs CPU single-particle
    ``metropolis_walk`` energy for the same trial (must agree within statistics).
"""

import numpy as np
import cupy as cp

from dipoles2d.config import system_from_config
from dipoles2d.trial import make_trial
from dipoles2d.geometry import square_box
from dipoles2d.dmc_gpu import _to_gpu_trial
from dipoles2d.vmc_gpu import _log_psi, vmc_energy_gpu
from dipoles2d.vmc import metropolis_walk, VMCSettings
from dipoles2d.initial import make_initial_positions


def deterministic_logpsi(phase, density, n_or_shape):
    cfg = {"phase": phase, "density": float(density),
           "trial": {"match_distance_fraction": 0.3}}
    if phase == "gas":
        cfg["n_particles"] = n_or_shape
    else:
        cfg["lattice_shape"] = n_or_shape
        cfg["trial"]["alpha"] = None
    box, lattice, N = system_from_config(cfg)
    alpha = 8.0 / lattice.spacing**2 if phase == "solid" else 0.0
    sites = lattice.sites if lattice is not None else None
    trial = make_trial(phase=phase, box=box, match_distance_fraction=0.3,
                       alpha=alpha, sites=sites)
    rng = np.random.default_rng(1)
    if phase == "gas":
        conf = rng.random((6, N, 2)) * box.lengths
    else:
        conf = sites[None] + 0.04 * rng.standard_normal((6, N, 2))
    conf = np.mod(conf, box.lengths)
    cpu = np.array([trial.log_value(c) for c in conf])
    gpu = cp.asnumpy(_log_psi(cp.asarray(conf), _to_gpu_trial(trial)))
    rel = np.max(np.abs(gpu - cpu) / np.maximum(np.abs(cpu), 1e-9))
    print(f"  [logPsi] {phase:5s} N={N:3d}: max rel err = {rel:.2e}  "
          f"(cpu {cpu[:2]}, gpu {gpu[:2]})")
    assert rel < 1e-9, "log_psi mismatch"


def statistical_energy():
    # Small gas system so the CPU chain is affordable.
    density, N = 64.0, 16
    box = square_box(N, density)
    trial = make_trial(phase="gas", box=box, match_distance_fraction=0.3)

    # CPU VMC (single-particle Metropolis).
    rng = np.random.default_rng(7)
    init = make_initial_positions(phase="gas", box=box, rng=rng, n_particles=N)
    cpu = metropolis_walk(trial, init,
                          VMCSettings(steps=120000, burn_in=20000, thin=20, seed=7))
    # GPU VMC (whole-config Metropolis).
    gt = _to_gpu_trial(trial)
    gpu = vmc_energy_gpu(gt, n_particles=N, walkers=512, sweeps=4000,
                         burn_in=1000, measure_every=5, seed=7)

    diff = abs(cpu.energy_mean - gpu.energy_per_particle)
    comb = np.hypot(cpu.energy_stderr, gpu.stderr)
    print(f"  [E/N]  CPU={cpu.energy_mean:.4g}+/-{cpu.energy_stderr:.2g}  "
          f"GPU={gpu.energy_per_particle:.4g}+/-{gpu.stderr:.2g}  "
          f"acc={gpu.acceptance:.2f}  |diff|={diff:.3g} ({diff/comb:.1f} sigma)")
    assert diff < 5.0 * comb + 0.02 * abs(cpu.energy_mean), "VMC energy mismatch"


if __name__ == "__main__":
    print("Deterministic log Psi check:")
    deterministic_logpsi("gas", 256.0, 64)
    deterministic_logpsi("solid", 256.0, [8, 8])
    deterministic_logpsi("solid", 400.0, [12, 12])
    print("Statistical VMC energy check (GPU whole-config vs CPU single-particle):")
    statistical_energy()
    print("VMC VALIDATION PASSED")
