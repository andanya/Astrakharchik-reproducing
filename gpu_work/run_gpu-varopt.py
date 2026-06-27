"""Variationally-optimized GPU DMC for one config (-varopt pipeline).

For the config's (phase, density) it first **optimizes the trial wavefunction by
minimizing the VMC energy** (Rmatch for the gas; Rmatch and the Nosanow alpha for
the crystal), exactly the variational step of the Astrakharchik paper.  The
optimization is done on a cheap reference system (N=64) because the optimal
*physical* matching distance and the Nosanow strength depend on density, not on
system size; they are then mapped to this job's actual N and fed into the same
DMC engine used by the baseline.

Output JSON matches the baseline schema (so `dipoles2d analyze` works unchanged)
plus the optimized parameters and the VMC scan for provenance.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from dipoles2d.cli import _settings
from dipoles2d.config import load_yaml, system_from_config
from dipoles2d.dmc import DMCSettings
from dipoles2d.dmc_gpu import run_dmc_gpu
from dipoles2d.results import dmc_result_record, write_json
from dipoles2d.trial import make_trial
from dipoles2d.vmc_gpu import optimize_from_config


REF_GAS_N = 64
REF_SOLID_SHAPE = [8, 8]


def main() -> int:
    ap = argparse.ArgumentParser(prog="run_gpu-varopt")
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

    # 1. Variational optimization on a cheap reference system at this density.
    ref_cfg = {"phase": phase, "density": density, "varopt": config.get("varopt", {})}
    if phase == "gas":
        ref_cfg["n_particles"] = REF_GAS_N
    else:
        ref_cfg["lattice_shape"] = REF_SOLID_SHAPE
    ref_box, _, _ = system_from_config(ref_cfg)

    t_opt = time.time()
    opt = optimize_from_config(ref_cfg)
    opt_seconds = time.time() - t_opt

    # 2. Map the optimized *physical* Rmatch to this job's box; alpha is the same
    #    at fixed density (spacing depends on density, not N).
    rmatch_phys = opt.match_distance_fraction * ref_box.cutoff_length
    job_fraction = min(max(rmatch_phys / box.cutoff_length, 0.02), 0.45)
    alpha = opt.alpha

    sites = lattice.sites if lattice is not None else None
    trial = make_trial(phase=phase, box=box, match_distance_fraction=job_fraction,
                       alpha=alpha if phase == "solid" else 0.0, sites=sites)

    # 3. DMC with the optimized trial.
    t_dmc = time.time()
    result = run_dmc_gpu(
        trial, density=density, phase=phase, n_particles=n_particles,
        settings=settings, sites=sites, progress_every=args.progress_every,
    )
    dmc_seconds = time.time() - t_dmc

    record = dmc_result_record(result, name=name, config_path=str(args.config))
    record["backend"] = "gpu"
    record["pipeline"] = "varopt"
    record["opt"] = {
        "match_distance_fraction_ref": opt.match_distance_fraction,
        "match_distance_fraction_job": job_fraction,
        "rmatch_phys": rmatch_phys,
        "alpha": alpha,
        "vmc_energy_per_particle": opt.vmc_energy_per_particle,
        "vmc_stderr": opt.vmc_stderr,
        "ref_size": REF_GAS_N if phase == "gas" else REF_SOLID_SHAPE,
        "scan": opt.scan,
    }
    record["opt_seconds"] = opt_seconds
    record["dmc_seconds"] = dmc_seconds
    write_json(args.output, record)
    print(
        f"{name}: opt[frac_ref={opt.match_distance_fraction:.3g} "
        f"frac_job={job_fraction:.3g} alpha={alpha:.4g} "
        f"E_vmc/N={opt.vmc_energy_per_particle:.6g}]  "
        f"DMC E/N={record['energy_raw']:.8g} +/- {record['energy_stderr']:.2g}, "
        f"tail-corrected={record['energy_tail_corrected']:.8g}  "
        f"[opt {opt_seconds:.0f}s + dmc {dmc_seconds:.0f}s]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
