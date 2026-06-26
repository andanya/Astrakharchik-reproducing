"""Generate the transition-focused EoS grid of per-job DMC configs.

Both phases (gas + triangular crystal) are simulated, metastably, across a band
of densities bracketing the expected quantum-melting point n r0^2 ~ 290, at
several system sizes for the E(N) = E_th + C/sqrt(N) finite-size extrapolation.
The gas-crystal energy crossing of the fitted equations of state then locates
the transition.

DMC parameters use a per-point time step scaled so the extensive branching
exponent stays comparable across density and N (calibrated by the benchmark),
and a total projection time long enough to converge the energy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

# --- Calibrated DMC parameters (from gpu_work/benchmark-baseline.py + gas_diag-baseline.py) -----
# Benchmark at x=256,N=64 showed the energy is flat (timestep bias negligible)
# across dt = 1e-6..3e-5, so dt ~ 1e-5 is safe.  We scale dt ~ 1/(sqrt(N) x^3/2)
# to hold the extensive branching-weight variance roughly constant, normalised
# so x=256,N=64 -> dt ~ 1e-5, and clamp into the verified-safe window.
WALKERS = 1024
TOTAL_STEPS = 24000
EQUILIBRATION = 6000
BLOCK_SIZE = 180
MATCH_FRACTION = 0.25
SEED = 20270601

TIME_STEP_COEFF = 1.0e-5 * (64 ** 0.5) * (256.0 ** 1.5)  # ~= 0.328
TIME_STEP_MIN = 1.0e-6
TIME_STEP_MAX = 2.0e-5

DENSITIES = [120, 160, 200, 256, 320, 400, 512]
GAS_SIZES = [64, 144, 256]
SOLID_SHAPES = [(8, 8), (12, 12), (16, 16)]  # N = 64, 144, 256


def time_step(n_particles: int, density: float) -> float:
    dt = TIME_STEP_COEFF / (n_particles ** 0.5 * density ** 1.5)
    return float(min(max(dt, TIME_STEP_MIN), TIME_STEP_MAX))


def dmc_block(n_particles: int, density: float) -> dict:
    dt = time_step(n_particles, density)
    # Mean spacing for a gentle drift clip (paper-style stabilization).
    return {
        "walkers": WALKERS,
        "steps": TOTAL_STEPS,
        "equilibration": EQUILIBRATION,
        "block_size": BLOCK_SIZE,
        "time_step": float(f"{dt:.6e}"),
        "seed": SEED,
        "max_log_weight": 35.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default="configs/gpu_prod")
    ap.add_argument("--results-dir", default="results/gpu_prod")
    ap.add_argument("--manifest", default="runs/gpu_prod_manifest.txt")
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
                "name": name,
                "phase": "gas",
                "density": float(density),
                "n_particles": int(n),
                "trial": {"match_distance_fraction": MATCH_FRACTION},
                "dmc": dmc_block(n, density),
            }
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            entries.append(name)
        for (nx, ny) in SOLID_SHAPES:
            n = nx * ny
            name = f"solid_x{density}_N{n}"
            cfg = {
                "name": name,
                "phase": "solid",
                "density": float(density),
                "lattice_shape": [nx, ny],
                "trial": {"match_distance_fraction": MATCH_FRACTION},
                "dmc": dmc_block(n, density),
            }
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            entries.append(name)

    Path(args.manifest).write_text("\n".join(entries) + "\n")
    print(f"Wrote {len(entries)} configs to {cdir}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
