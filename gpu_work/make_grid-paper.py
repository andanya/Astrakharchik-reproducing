"""Converged -paper grid: forward-walking pure g2 + dt->0 (in the runner) + more
statistics and more sizes than -paper-unstable.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml

WALKERS = 1536
TOTAL_STEPS = 30000
EQUILIBRATION = 8000
BLOCK_SIZE = 200
SEED = 20270601
TIME_STEP_COEFF = 1.0e-5 * (64 ** 0.5) * (256.0 ** 1.5)
TIME_STEP_MIN, TIME_STEP_MAX = 1.0e-6, 2.0e-5

DENSITIES = [200, 256, 320, 400]                                   # brackets ~290
GAS_SIZES = [64, 144, 256, 400]                                   # one more size
SOLID_SHAPES = [(7, 8), (10, 12), (14, 16), (16, 18)]             # N=56,120,224,288

VAROPT = {"tail_form": "product", "rmatch_fractions": [0.15, 0.20, 0.25, 0.30, 0.35],
          "alpha_coeffs": [6.0],
          "vmc": {"walkers": 512, "sweeps": 1000, "burn_in": 300, "measure_every": 5, "seed": 12345}}
FW = {"fw_steps": 60}


def dt(n, x):
    return float(min(max(TIME_STEP_COEFF / (n ** 0.5 * x ** 1.5), TIME_STEP_MIN), TIME_STEP_MAX))


def dmc_block(n, x):
    return {"walkers": WALKERS, "steps": TOTAL_STEPS, "equilibration": EQUILIBRATION,
            "block_size": BLOCK_SIZE, "time_step": float(f"{dt(n, x):.6e}"),
            "seed": SEED, "max_log_weight": 35.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default="configs/gpu_paper")
    ap.add_argument("--results-dir", default="results/gpu_paper")
    ap.add_argument("--manifest", default="runs/gpu_paper_manifest.txt")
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
                 "dmc": dmc_block(n, x), "varopt": VAROPT, "fw": FW}, sort_keys=False))
            entries.append(name)
        for (nx, ny) in SOLID_SHAPES:
            n = nx * ny; name = f"solid_x{x}_N{n}"
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(
                {"name": name, "phase": "solid", "density": float(x), "lattice_shape": [nx, ny],
                 "dmc": dmc_block(n, x), "varopt": VAROPT, "fw": FW}, sort_keys=False))
            entries.append(name)
    Path(a.manifest).write_text("\n".join(entries) + "\n")
    print(f"Wrote {len(entries)} converged -paper configs to {cdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
