"""Paper-faithful GPU DMC for one config (-paper / -paper-distorted pipeline).

Uses the STANDARD branching DMC (accept/reject + branching + population control)
and the MEASURED g2(r) tail correction (dipoles2d.dmc_gpu_std), with the crystal
localization fixed at the DMC-energy optimum (coeff 6) and Rmatch variationally
optimized.  No dt->0 extrapolation.

Output JSON keeps the keys the analyzer needs (phase, density, n_particles,
energy_tail_corrected, energy_stderr) plus provenance (optimized params, g2 tail,
acceptance, population).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from dipoles2d.cli import _settings
from dipoles2d.config import load_yaml, system_from_config
from dipoles2d.dmc import DMCSettings, tail_correction_per_particle
from dipoles2d.dmc_gpu_std import run_dmc_std
from dipoles2d.results import write_json
from dipoles2d.trial import make_trial
from dipoles2d.vmc_gpu import optimize_from_config

REF_GAS_N = 64
REF_SOLID_SHAPE = [7, 8]


def main() -> int:
    ap = argparse.ArgumentParser(prog="run_gpu-paper")
    ap.add_argument("config")
    ap.add_argument("--output", required=True)
    ap.add_argument("--progress-every", type=int, default=0)
    args = ap.parse_args()

    config = load_yaml(args.config)
    name = str(config.get("name", Path(args.config).stem))
    phase = str(config["phase"])
    density = float(config["density"])
    box, lattice, n_particles = system_from_config(config)
    settings = _settings(DMCSettings, config.get("dmc", {}))
    tail_form = str(config.get("varopt", {}).get("tail_form", "product"))

    # 1. Optimize Rmatch (alpha fixed to the localized branch) on a cheap reference.
    ref_cfg = {"phase": phase, "density": density, "varopt": config.get("varopt", {})}
    if phase == "gas":
        ref_cfg["n_particles"] = REF_GAS_N
    else:
        ref_cfg["lattice_shape"] = REF_SOLID_SHAPE
    ref_box, _, _ = system_from_config(ref_cfg)
    t_opt = time.time()
    opt = optimize_from_config(ref_cfg)
    opt_seconds = time.time() - t_opt

    rmatch_phys = opt.match_distance_fraction * ref_box.cutoff_length
    job_fraction = min(max(rmatch_phys / box.cutoff_length, 0.02), 0.45)
    alpha = opt.alpha
    sites = lattice.sites if lattice is not None else None
    trial = make_trial(phase=phase, box=box, match_distance_fraction=job_fraction,
                       alpha=alpha if phase == "solid" else 0.0, sites=sites,
                       tail_form=tail_form)

    # 2. Standard branching DMC with measured-g2 tail.
    t_dmc = time.time()
    res = run_dmc_std(trial, density=density, phase=phase, n_particles=n_particles,
                      settings=settings, sites=sites, progress_every=args.progress_every)
    dmc_seconds = time.time() - t_dmc

    g2_tail = res.g2_tail_per_particle
    g2unity_tail = tail_correction_per_particle(density, n_particles)
    record = {
        "name": name, "config_path": str(args.config),
        "phase": phase, "density": density, "n_particles": n_particles,
        "energy_raw": res.energy_mean, "energy_stderr": res.energy_stderr,
        "tail_correction": g2_tail,
        "energy_tail_corrected": res.energy_mean + g2_tail,
        "n_blocks": int(res.block_energies.size),
        "backend": "gpu", "pipeline": "paper",
        "dmc_algorithm": "standard_branching_boronat_casulleras",
        "tail_method": "extrapolated_pure_g2",
        "tail_g2unity_reference": g2unity_tail,
        "population_mean": float(res.population.mean()) if res.population.size else float("nan"),
        "population_min": int(res.population.min()) if res.population.size else 0,
        "population_max": int(res.population.max()) if res.population.size else 0,
        "opt": {
            "match_distance_fraction_job": job_fraction,
            "rmatch_phys": rmatch_phys, "alpha": alpha, "tail_form": tail_form,
            "vmc_energy_per_particle": opt.vmc_energy_per_particle,
        },
        "block_energies": res.block_energies.tolist(),
        "opt_seconds": opt_seconds, "dmc_seconds": dmc_seconds,
        "settings": {f: getattr(settings, f) for f in
                     ("walkers", "steps", "equilibration", "block_size",
                      "time_step", "seed", "max_log_weight")},
    }
    write_json(args.output, record)
    print(f"{name}: E/N={res.energy_mean:.8g} +/- {res.energy_stderr:.2g}  "
          f"tail(pure-g2)={g2_tail:.1f} (g2=1 ref {g2unity_tail:.1f})  "
          f"tail-corrected={record['energy_tail_corrected']:.8g}  "
          f"pop~{record['population_mean']:.0f}  "
          f"[opt {opt_seconds:.0f}s + dmc {dmc_seconds:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
