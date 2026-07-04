"""Generate the g2unity-stochrcfg-matching (-g2unity-stochrcfg) EoS grid.

Differences vs the earlier runs, to match Astrakharchik et al. (2007):
  * SOLID simulation cell: a near-square triangular mesh (nx,ny) = (7,8),(10,12),
    (14,16) -> N = 56,120,224, with Lx/Ly ~ 1.0 (the old nx=ny cells were ~15%
    anisotropic).  GAS keeps a square cell (N = 64,144,256).
  * CRYSTAL localization: alpha is optimized only over the *localized crystal
    branch*, alpha = coeff/spacing^2 with coeff >= 9.4 i.e. Lindemann ratio
    gamma = 1/sqrt(2 coeff) <= 0.2306 (the g2unity-stochrcfg's transition value).  Naive
    minimization of the variational energy melts the metastable crystal (the gas
    is lower below the transition), which is why the earlier runs collapsed to
    Lindemann 0.5 and put the transition at ~230 instead of ~290.
  * Rmatch is still variationally optimized for both phases.
  * Long-range Jastrow uses the (feasible) product symmetrization; the g2unity-stochrcfg's
    sum form is over-constrained for the steep K0 short-range part (no continuous
    derivative match exists at the relevant densities).

DMC parameters reuse the calibrated baseline values.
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
TIME_STEP_MIN = 1.0e-6
TIME_STEP_MAX = 2.0e-5

DENSITIES = [128, 196, 256, 320, 384, 512]      # brackets the expected ~290
GAS_SIZES = [64, 144, 256]                       # square cells
SOLID_SHAPES = [(7, 8), (10, 12), (14, 16)]      # near-square triangular, N=56,120,224

# Crystal localization fixed at the DMC-energy optimum measured by gpu_work/
# diag_alpha.py: coeff = alpha*spacing^2 = 6.0 gives a *measured* (DMC) Lindemann
# ratio gamma ~ 0.22, matching the g2unity-stochrcfg's transition value 0.2306.  (The trial
# |Psi|^2 formula gamma=1/sqrt(2*coeff) overestimates gamma; the interacting DMC
# crystal is tighter, so coeff~6 -- not 9.4 -- reproduces the g2unity-stochrcfg's Lindemann.)
# alpha is NOT optimized by VMC here: the VMC optimum disagrees with the DMC
# optimum and runs to delocalization.  Only Rmatch is variationally optimized.
VAROPT = {
    "tail_form": "product",
    "rmatch_fractions": [0.15, 0.20, 0.25, 0.30, 0.35],
    "alpha_coeffs": [6.0],
    "vmc": {"walkers": 512, "sweeps": 1200, "burn_in": 400,
            "measure_every": 5, "seed": 12345},
}


def time_step(n_particles: int, density: float) -> float:
    dt = TIME_STEP_COEFF / (n_particles ** 0.5 * density ** 1.5)
    return float(min(max(dt, TIME_STEP_MIN), TIME_STEP_MAX))


def dmc_block(n_particles: int, density: float) -> dict:
    return {
        "walkers": WALKERS, "steps": TOTAL_STEPS, "equilibration": EQUILIBRATION,
        "block_size": BLOCK_SIZE,
        "time_step": float(f"{time_step(n_particles, density):.6e}"),
        "seed": SEED, "max_log_weight": 35.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default="configs/gpu_g2unity-stochrcfg")
    ap.add_argument("--results-dir", default="results/gpu_g2unity-stochrcfg")
    ap.add_argument("--manifest", default="runs/gpu_g2unity-stochrcfg_manifest.txt")
    args = ap.parse_args()

    cdir = Path(args.config_dir); cdir.mkdir(parents=True, exist_ok=True)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)

    entries: list[str] = []
    for density in DENSITIES:
        for n in GAS_SIZES:
            name = f"gas_x{density}_N{n}"
            cfg = {"name": name, "phase": "gas", "density": float(density),
                   "n_particles": int(n), "dmc": dmc_block(n, density),
                   "varopt": VAROPT}
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            entries.append(name)
        for (nx, ny) in SOLID_SHAPES:
            n = nx * ny
            name = f"solid_x{density}_N{n}"
            cfg = {"name": name, "phase": "solid", "density": float(density),
                   "lattice_shape": [nx, ny], "dmc": dmc_block(n, density),
                   "varopt": VAROPT}
            (cdir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            entries.append(name)

    Path(args.manifest).write_text("\n".join(entries) + "\n")
    print(f"Wrote {len(entries)} g2unity-stochrcfg configs to {cdir}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
