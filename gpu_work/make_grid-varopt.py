"""Generate the -varopt EoS grid: same physical grid as the baseline, but with a
``varopt`` block instructing the runner to optimize the trial wavefunction (VMC
energy minimization) at each density before the DMC run.

The trial parameters are NOT fixed here (they are optimized at runtime by
gpu_work/run_gpu-varopt.py); the DMC block reuses the baseline calibration.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

# Same calibrated DMC parameters as the baseline grid.
WALKERS = 1024
TOTAL_STEPS = 24000
EQUILIBRATION = 6000
BLOCK_SIZE = 180
SEED = 20270601

TIME_STEP_COEFF = 1.0e-5 * (64 ** 0.5) * (256.0 ** 1.5)  # ~= 0.328
TIME_STEP_MIN = 1.0e-6
TIME_STEP_MAX = 2.0e-5

DENSITIES = [120, 160, 200, 256, 320, 400, 512]
GAS_SIZES = [64, 144, 256]
SOLID_SHAPES = [(8, 8), (12, 12), (16, 16)]  # N = 64, 144, 256

# Variational scan (minimize VMC energy): Rmatch fraction for both phases, plus
# the dimensionless Nosanow strength alpha = alpha_coeff / spacing^2 for the solid.
VAROPT = {
    "rmatch_fractions": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
    "alpha_coeffs": [2.0, 4.0, 8.0, 16.0, 32.0],
    "vmc": {"walkers": 512, "sweeps": 1000, "burn_in": 300,
            "measure_every": 5, "seed": 12345},
}


def time_step(n_particles: int, density: float) -> float:
    dt = TIME_STEP_COEFF / (n_particles ** 0.5 * density ** 1.5)
    return float(min(max(dt, TIME_STEP_MIN), TIME_STEP_MAX))


def dmc_block(n_particles: int, density: float) -> dict:
    return {
        "walkers": WALKERS,
        "steps": TOTAL_STEPS,
        "equilibration": EQUILIBRATION,
        "block_size": BLOCK_SIZE,
        "time_step": float(f"{time_step(n_particles, density):.6e}"),
        "seed": SEED,
        "max_log_weight": 35.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default="configs/gpu_varopt")
    ap.add_argument("--results-dir", default="results/gpu_varopt")
    ap.add_argument("--manifest", default="runs/gpu_varopt_manifest.txt")
    args = ap.parse_args()

    cdir = Path(args.config_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)

    entries: list[str] = []
    for density in DENSITIES:
        for n in GAS_SIZES:
            name = f"gas_x{density}_N{n}"
            cfg = {
                "name": name, "phase": "gas", "density": float(density),
                "n_particles": int(n),
                "dmc": dmc_block(n, density), "varopt": VAROPT,
            }
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            entries.append(name)
        for (nx, ny) in SOLID_SHAPES:
            n = nx * ny
            name = f"solid_x{density}_N{n}"
            cfg = {
                "name": name, "phase": "solid", "density": float(density),
                "lattice_shape": [nx, ny],
                "dmc": dmc_block(n, density), "varopt": VAROPT,
            }
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            entries.append(name)

    Path(args.manifest).write_text("\n".join(entries) + "\n")
    print(f"Wrote {len(entries)} varopt configs to {cdir}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
