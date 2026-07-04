"""Paper-matching GPU DMC for one config (-g2unity-stochrcfg pipeline).

Same optimize-then-DMC structure as run_gpu-varopt.py, but with the g2unity-stochrcfg-faithful
setup: near-square triangular solid cells (reference [7,8]), and the crystal
localization fixed to the DMC-energy optimum (coeff 6, measured Lindemann ~0.22 =
the g2unity-stochrcfg's 0.2306); only Rmatch is variationally optimized.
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
REF_SOLID_SHAPE = [7, 8]   # near-square triangular reference (N=56)


def main() -> int:
    ap = argparse.ArgumentParser(prog="run_gpu-g2unity-stochrcfg")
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

    # 1. Variational optimization (Rmatch; alpha fixed to the localized branch)
    #    on a cheap near-square reference system at this density.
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

    # 2. DMC with the g2unity-stochrcfg-faithful trial.
    t_dmc = time.time()
    result = run_dmc_gpu(
        trial, density=density, phase=phase, n_particles=n_particles,
        settings=settings, sites=sites, progress_every=args.progress_every,
    )
    dmc_seconds = time.time() - t_dmc

    record = dmc_result_record(result, name=name, config_path=str(args.config))
    record["backend"] = "gpu"
    record["pipeline"] = "g2unity-stochrcfg"
    record["opt"] = {
        "match_distance_fraction_ref": opt.match_distance_fraction,
        "match_distance_fraction_job": job_fraction,
        "rmatch_phys": rmatch_phys,
        "alpha": alpha,
        "tail_form": tail_form,
        "vmc_energy_per_particle": opt.vmc_energy_per_particle,
        "ref_size": REF_GAS_N if phase == "gas" else REF_SOLID_SHAPE,
        "scan": opt.scan,
    }
    record["opt_seconds"] = opt_seconds
    record["dmc_seconds"] = dmc_seconds
    write_json(args.output, record)
    print(
        f"{name}: opt[frac_job={job_fraction:.3g} alpha={alpha:.4g}]  "
        f"DMC E/N={record['energy_raw']:.8g} +/- {record['energy_stderr']:.2g}, "
        f"tail-corrected={record['energy_tail_corrected']:.8g}  "
        f"[opt {opt_seconds:.0f}s + dmc {dmc_seconds:.0f}s]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
