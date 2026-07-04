"""Generate the -resolve grid: one combined run to close the ~0.4% energy offset
vs Astrakharchik PRL 98, 060405.

Diagnosis it encodes (see EXPERIMENTS.md):
  1. The paper extrapolated E(N) with N up to ~1000 (Fig. 1 inset); we stopped at
     N<=400, and our own Ewald E(N) increments visibly violate the 1/sqrt(N) form
     -> our E_th very likely under-extrapolated by ~0.2-0.4% (the whole offset).
  2. The paper's Eq. (2) tail implies the potential is TRUNCATED at r < L/2; our
     code sums all min-image pairs, so our per-N energies sit ABOVE (corner double
     count ~ 1/sqrt(N)) while the paper's sit BELOW E_th.  A "cut" pipeline
     reproduces their scheme exactly for a point-by-point inset overlay.
  3. dt / walker ladders rule out time-step and population-control bias.
  4. The full paper density grid (32..1024) allows fitting THEIR EoS form over
     THEIR range and comparing (a1,a2,a3) like for like; the high-x solid points
     are anchored by the exact classical Madelung + harmonic ZPE.

Manifest is priority-ordered: the decisive cheap pieces first so even a single
24 h worker resolves the question.

Results dirs (kept separate so the standard analyzer never mixes schemes):
  results/gpu_resolve-ewald/     exact-Ewald configs (mergeable with results/gpu_ewald)
  results/gpu_resolve-cut/       paper-scheme (cut at L/2 + analytic tail)
  results/gpu_resolve-variants/  dt / walker ladders (custom analysis only)
"""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml

WALKERS = 1024
TOTAL_STEPS = 20000
EQUILIBRATION = 5000
BIG_N = 400                      # N >= BIG_N: longer runs
BIG_STEPS = 24000
BIG_EQUILIBRATION = 6000
BLOCK_SIZE = 150
SEED_BASE = 20270701
TIME_STEP_COEFF = 1.0e-5 * (64 ** 0.5) * (256.0 ** 1.5)   # same rule as -ewald
TIME_STEP_MIN, TIME_STEP_MAX = 1.0e-6, 2.0e-5

# Near-square triangular cells (nx, ny): N = nx*ny, Ly/Lx = (ny/nx)*sqrt(3)/2.
# 30, 90, 288, 1020 match the paper's Fig.1-inset sizes (1/N = .0333,.011,.0035,.001).
# NOTE: ny MUST BE EVEN (row-shifted triangular PBC cell); (18,21) and (20,23)
# failed for this reason and were replaced by (19,22)=418 and (21,24)=504.
SOLID_SHAPES = {30: (5, 6), 56: (7, 8), 90: (9, 10), 120: (10, 12), 224: (14, 16),
                288: (16, 18), 418: (19, 22), 504: (21, 24), 1020: (30, 34)}

VAROPT = {"tail_form": "product",
          "rmatch_fractions": [0.15, 0.20, 0.25, 0.30, 0.35],
          "alpha_coeffs": [6.0],
          "vmc": {"walkers": 512, "sweeps": 1000, "burn_in": 300, "measure_every": 5, "seed": 12345}}
EWALD = {"eta_scale": 6.0, "g_shells": 8}

# --- run plan -----------------------------------------------------------------
X_INSET = 256                                     # the paper's finite-size study
CUT_SOLID_N = [30, 56, 90, 120, 224, 288, 504]    # + 1020 scheduled later (big)
CUT_GAS_N = [64, 144, 256, 400]
EWALD_LARGE = [("gas", 400), ("gas", 900), ("solid", 504), ("solid", 1020)]
# variants at x=256 (Ewald): population-control and time-step ladders
WALKER_VARIANTS = [("gas", 256, 2048), ("gas", 256, 4096), ("solid", 224, 4096)]
DT_VARIANTS = [("gas", 256, 0.5), ("gas", 256, 2.0), ("solid", 224, 0.5), ("solid", 224, 2.0)]
# EoS grid: the paper densities missing from the finished -ewald run
# (x = 200, 256, 320, 400 are reused from results/gpu_ewald)
EOS_DENSITIES = [32, 48, 64, 96, 128, 196, 384, 512, 768, 1024]
EOS_GAS_N = [64, 144, 256]
EOS_SOLID_N = [56, 120, 224]
EOS_FOURTH_SIZE_AT = [128, 512]                   # extra size for the 1/sqrt(N) check


def dt(n, x, mult=1.0):
    v = TIME_STEP_COEFF / (n ** 0.5 * x ** 1.5)
    return float(min(max(v, TIME_STEP_MIN), TIME_STEP_MAX)) * mult


def dmc_block(n, x, *, walkers=WALKERS, dt_mult=1.0, seed):
    big = n >= BIG_N
    return {"walkers": int(walkers),
            "steps": BIG_STEPS if big else TOTAL_STEPS,
            "equilibration": BIG_EQUILIBRATION if big else EQUILIBRATION,
            "block_size": BLOCK_SIZE, "time_step": float(f"{dt(n, x, dt_mult):.6e}"),
            "seed": int(seed), "max_log_weight": 35.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default="configs/gpu_resolve")
    ap.add_argument("--manifest", default="runs/gpu_resolve_manifest.txt")
    a = ap.parse_args()
    cdir = Path(a.config_dir); cdir.mkdir(parents=True, exist_ok=True)
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    for sub in ("gpu_resolve-ewald", "gpu_resolve-cut", "gpu_resolve-variants"):
        Path("results", sub).mkdir(parents=True, exist_ok=True)

    entries: list[str] = []   # manifest lines: "<name>\t<results_subdir>"
    seed = [SEED_BASE]

    def emit(name, cfg, subdir):
        cfg["name"] = name
        (cdir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        entries.append(f"{name}\t{subdir}")

    def gas_cfg(x, n, pipeline, *, walkers=WALKERS, dt_mult=1.0):
        seed[0] += 1
        c = {"pipeline": pipeline, "phase": "gas", "density": float(x),
             "n_particles": int(n),
             "dmc": dmc_block(n, x, walkers=walkers, dt_mult=dt_mult, seed=seed[0]),
             "varopt": VAROPT}
        if pipeline == "ewald":
            c["ewald"] = EWALD
        return c

    def solid_cfg(x, n, pipeline, *, walkers=WALKERS, dt_mult=1.0):
        seed[0] += 1
        nx, ny = SOLID_SHAPES[n]
        c = {"pipeline": pipeline, "phase": "solid", "density": float(x),
             "lattice_shape": [nx, ny],
             "dmc": dmc_block(n, x, walkers=walkers, dt_mult=dt_mult, seed=seed[0]),
             "varopt": VAROPT}
        if pipeline == "ewald":
            c["ewald"] = EWALD
        return c

    # --- A1: paper-scheme finite-size study at x=256, solid (inset overlay) ----
    for n in CUT_SOLID_N:
        emit(f"cut_solid_x{X_INSET}_N{n}", solid_cfg(X_INSET, n, "cut"), "gpu_resolve-cut")
    # --- A3: paper-scheme gas sizes at x=256 -----------------------------------
    for n in CUT_GAS_N:
        emit(f"cut_gas_x{X_INSET}_N{n}", gas_cfg(X_INSET, n, "cut"), "gpu_resolve-cut")
    # --- B: dt / walker ladders (Ewald, x=256) ---------------------------------
    for phase, n, w in WALKER_VARIANTS:
        cfg = (gas_cfg if phase == "gas" else solid_cfg)(X_INSET, n, "ewald", walkers=w)
        emit(f"var_{phase}_x{X_INSET}_N{n}_w{w}", cfg, "gpu_resolve-variants")
    for phase, n, m in DT_VARIANTS:
        cfg = (gas_cfg if phase == "gas" else solid_cfg)(X_INSET, n, "ewald", dt_mult=m)
        tag = str(m).replace(".", "p")
        emit(f"var_{phase}_x{X_INSET}_N{n}_dtx{tag}", cfg, "gpu_resolve-variants")
    # --- A1 (big) + A2: large-N at x=256 ---------------------------------------
    emit(f"cut_solid_x{X_INSET}_N1020", solid_cfg(X_INSET, 1020, "cut"), "gpu_resolve-cut")
    for phase, n in EWALD_LARGE:
        cfg = (gas_cfg if phase == "gas" else solid_cfg)(X_INSET, n, "ewald")
        emit(f"{phase}_x{X_INSET}_N{n}", cfg, "gpu_resolve-ewald")
    # --- C: Ewald EoS on the paper's density grid ------------------------------
    for x in EOS_DENSITIES:
        for n in EOS_GAS_N:
            emit(f"gas_x{x}_N{n}", gas_cfg(x, n, "ewald"), "gpu_resolve-ewald")
        for n in EOS_SOLID_N:
            emit(f"solid_x{x}_N{n}", solid_cfg(x, n, "ewald"), "gpu_resolve-ewald")
    for x in EOS_FOURTH_SIZE_AT:
        emit(f"gas_x{x}_N400", gas_cfg(x, 400, "ewald"), "gpu_resolve-ewald")
        emit(f"solid_x{x}_N418", solid_cfg(x, 418, "ewald"), "gpu_resolve-ewald")

    Path(a.manifest).write_text("\n".join(entries) + "\n")
    print(f"Wrote {len(entries)} resolve configs to {cdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
