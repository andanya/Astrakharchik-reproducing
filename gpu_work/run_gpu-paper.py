"""Converged paper-faithful GPU DMC for one config (-paper).

Adds the convergence features that let the paper's measured-g2 approach work,
which the -paper-unstable run lacked:
  * forward-walking PURE g2 estimator for the tail (dipoles2d.dmc_gpu_fw);
  * dt->0 extrapolation: run at dt and 2*dt (same #steps -> 2*dt projects more
    imaginary time), then E(dt->0) = 2 E(dt) - E(2 dt) (removes the O(dt) bias);
  * more statistics (more walkers/steps) and more system sizes (set in the grid).

The crystal localization is fixed at coeff 6; Rmatch is variationally optimized.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from dipoles2d.cli import _settings
from dipoles2d.config import load_yaml, system_from_config
from dipoles2d.dmc import DMCSettings
from dipoles2d.dmc_gpu_fw import run_dmc_fw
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
    phase = str(config["phase"]); density = float(config["density"])
    box, lattice, n_particles = system_from_config(config)
    base = _settings(DMCSettings, config.get("dmc", {}))
    fw_steps = int(config.get("fw", {}).get("fw_steps", 60))

    # Rmatch optimization on a cheap reference.
    ref_cfg = {"phase": phase, "density": density, "varopt": config.get("varopt", {})}
    if phase == "gas":
        ref_cfg["n_particles"] = REF_GAS_N
    else:
        ref_cfg["lattice_shape"] = REF_SOLID_SHAPE
    ref_box, _, _ = system_from_config(ref_cfg)
    t_opt = time.time(); opt = optimize_from_config(ref_cfg); opt_seconds = time.time() - t_opt
    job_fraction = min(max(opt.match_distance_fraction * ref_box.cutoff_length / box.cutoff_length, 0.02), 0.45)
    sites = lattice.sites if lattice is not None else None
    trial = make_trial(phase=phase, box=box, match_distance_fraction=job_fraction,
                       alpha=opt.alpha if phase == "solid" else 0.0, sites=sites)

    # dt -> 0 from two time steps (dt, 2 dt).
    runs = {}
    t_dmc = time.time()
    for label, dt in (("dt", base.time_step), ("2dt", 2.0 * base.time_step)):
        s = DMCSettings(**{**{f: getattr(base, f) for f in
                             ("walkers", "steps", "equilibration", "block_size",
                              "seed", "max_log_weight", "drift_clip")}, "time_step": dt})
        r = run_dmc_fw(trial, density=density, phase=phase, n_particles=n_particles,
                       settings=s, sites=sites, fw_steps=fw_steps,
                       progress_every=args.progress_every)
        runs[label] = r
    dmc_seconds = time.time() - t_dmc

    e_dt, e_2dt = runs["dt"].energy_mean, runs["2dt"].energy_mean
    t_dt, t_2dt = runs["dt"].g2_tail_per_particle, runs["2dt"].g2_tail_per_particle
    e_extrap = 2.0 * e_dt - e_2dt                 # dt -> 0
    tail_extrap = 2.0 * t_dt - t_2dt
    # error from the dt run (extrapolation roughly doubles it)
    stderr = 2.0 * runs["dt"].energy_stderr

    record = {
        "name": name, "config_path": str(args.config),
        "phase": phase, "density": density, "n_particles": n_particles,
        "energy_raw": e_extrap, "energy_stderr": stderr,
        "tail_correction": tail_extrap,
        "energy_tail_corrected": e_extrap + tail_extrap,
        "backend": "gpu", "pipeline": "paper",
        "dmc_algorithm": "branching_forward_walking",
        "tail_method": "pure_g2_forward_walking",
        "dt_extrapolation": {"E_dt": e_dt, "E_2dt": e_2dt, "E_dt0": e_extrap,
                             "tail_dt": t_dt, "tail_2dt": t_2dt, "tail_dt0": tail_extrap,
                             "dt": base.time_step},
        "opt": {"match_distance_fraction_job": job_fraction, "alpha": opt.alpha},
        "population_mean": float(runs["dt"].population.mean()),
        "n_blocks": int(runs["dt"].block_energies.size),
        "opt_seconds": opt_seconds, "dmc_seconds": dmc_seconds,
        "settings": {f: getattr(base, f) for f in
                     ("walkers", "steps", "equilibration", "block_size", "time_step", "seed")},
    }
    write_json(args.output, record)
    print(f"{name}: E/N(dt->0)={e_extrap:.8g} +/- {stderr:.2g}  (dt {e_dt:.1f}, 2dt {e_2dt:.1f})  "
          f"pure-g2 tail={tail_extrap:.1f}  tail-corr={record['energy_tail_corrected']:.8g}  "
          f"[opt {opt_seconds:.0f}s + dmc {dmc_seconds:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
