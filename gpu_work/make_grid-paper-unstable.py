"""Generate the -paper (near-square) or -paper-distorted (nx=ny) EoS grid.

Both use the standard-DMC + measured-g2 backend (run_gpu-paper.py).  The only
difference is the SOLID cell shape:
  * --distorted off (default): near-square triangular (7,8),(10,12),(14,16) -> N=56,120,224
  * --distorted on:            anisotropic nx=ny (8,8),(12,12),(16,16)    -> N=64,144,256
This isolates the simulation-cell-shape effect with the corrected method.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

WALKERS = 1024
TOTAL_STEPS = 24000
EQUILIBRATION = 6000
BLOCK_SIZE = 180
SEED = 20270601
TIME_STEP_COEFF = 1.0e-5 * (64 ** 0.5) * (256.0 ** 1.5)
TIME_STEP_MIN, TIME_STEP_MAX = 1.0e-6, 2.0e-5

DENSITIES = [128, 196, 256, 320, 384, 512]
GAS_SIZES = [64, 144, 256]
SOLID_NEAR_SQUARE = [(7, 8), (10, 12), (14, 16)]   # N=56,120,224
SOLID_DISTORTED = [(8, 8), (12, 12), (16, 16)]     # N=64,144,256 (anisotropic, Lx/Ly~1.155)

VAROPT = {
    "tail_form": "product",
    "rmatch_fractions": [0.15, 0.20, 0.25, 0.30, 0.35],
    "alpha_coeffs": [6.0],
    "vmc": {"walkers": 512, "sweeps": 1200, "burn_in": 400,
            "measure_every": 5, "seed": 12345},
}


def time_step(n, x):
    return float(min(max(TIME_STEP_COEFF / (n ** 0.5 * x ** 1.5), TIME_STEP_MIN), TIME_STEP_MAX))


def dmc_block(n, x):
    return {"walkers": WALKERS, "steps": TOTAL_STEPS, "equilibration": EQUILIBRATION,
            "block_size": BLOCK_SIZE, "time_step": float(f"{time_step(n, x):.6e}"),
            "seed": SEED, "max_log_weight": 35.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distorted", action="store_true")
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()

    shapes = SOLID_DISTORTED if args.distorted else SOLID_NEAR_SQUARE
    cdir = Path(args.config_dir); cdir.mkdir(parents=True, exist_ok=True)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)

    entries: list[str] = []
    for x in DENSITIES:
        for n in GAS_SIZES:
            name = f"gas_x{x}_N{n}"
            cfg = {"name": name, "phase": "gas", "density": float(x),
                   "n_particles": int(n), "dmc": dmc_block(n, x), "varopt": VAROPT}
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            entries.append(name)
        for (nx, ny) in shapes:
            n = nx * ny
            name = f"solid_x{x}_N{n}"
            cfg = {"name": name, "phase": "solid", "density": float(x),
                   "lattice_shape": [nx, ny], "dmc": dmc_block(n, x), "varopt": VAROPT}
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            entries.append(name)

    Path(args.manifest).write_text("\n".join(entries) + "\n")
    kind = "distorted (nx=ny)" if args.distorted else "near-square"
    print(f"Wrote {len(entries)} {kind} configs to {cdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
