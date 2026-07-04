"""Generate the -ewald-distorted EoS grid: identical to -ewald but with DISTORTED
(nx=ny rhombic) solid cells, to test whether the exact Ewald sum is cell-shape
robust (the min-image+tail runs collapsed the crystal for distorted cells; Ewald
should not, since it sums 1/r^3 exactly for any commensurate shape).

Gas branch is identical to -ewald (square cell) and is reused, not recomputed.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml

WALKERS = 1024
TOTAL_STEPS = 20000
EQUILIBRATION = 5000
BLOCK_SIZE = 150
SEED = 20270601
TIME_STEP_COEFF = 1.0e-5 * (64 ** 0.5) * (256.0 ** 1.5)
TIME_STEP_MIN, TIME_STEP_MAX = 1.0e-6, 2.0e-5

DENSITIES = [200, 256, 320, 400]                 # same as -ewald
GAS_SIZES = [64, 144, 256]                       # identical to -ewald (reused)
SOLID_SHAPES = [(8, 8), (12, 12), (16, 16)]      # DISTORTED nx=ny, N=64,144,256

VAROPT = {"tail_form": "product",
          "rmatch_fractions": [0.15, 0.20, 0.25, 0.30, 0.35],
          "alpha_coeffs": [6.0],
          "vmc": {"walkers": 512, "sweeps": 1000, "burn_in": 300, "measure_every": 5, "seed": 12345}}
EWALD = {"eta_scale": 6.0, "g_shells": 8}


def dt(n, x):
    return float(min(max(TIME_STEP_COEFF / (n ** 0.5 * x ** 1.5), TIME_STEP_MIN), TIME_STEP_MAX))


def dmc_block(n, x):
    return {"walkers": WALKERS, "steps": TOTAL_STEPS, "equilibration": EQUILIBRATION,
            "block_size": BLOCK_SIZE, "time_step": float(f"{dt(n, x):.6e}"),
            "seed": SEED, "max_log_weight": 35.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default="configs/gpu_ewald-distorted")
    ap.add_argument("--results-dir", default="results/gpu_ewald-distorted")
    ap.add_argument("--manifest", default="runs/gpu_ewald-distorted_manifest.txt")
    a = ap.parse_args()
    cdir = Path(a.config_dir); cdir.mkdir(parents=True, exist_ok=True)
    Path(a.results_dir).mkdir(parents=True, exist_ok=True)
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for x in DENSITIES:
        for n in GAS_SIZES:
            name = f"gas_x{x}_N{n}"
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(
                {"name": name, "phase": "gas", "density": float(x), "n_particles": int(n),
                 "dmc": dmc_block(n, x), "varopt": VAROPT, "ewald": EWALD}, sort_keys=False))
            entries.append(name)
        for (nx, ny) in SOLID_SHAPES:
            n = nx * ny; name = f"solid_x{x}_N{n}"
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(
                {"name": name, "phase": "solid", "density": float(x), "lattice_shape": [nx, ny],
                 "dmc": dmc_block(n, x), "varopt": VAROPT, "ewald": EWALD}, sort_keys=False))
            entries.append(name)
    Path(a.manifest).write_text("\n".join(entries) + "\n")
    print(f"Wrote {len(entries)} ewald-distorted configs to {cdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
