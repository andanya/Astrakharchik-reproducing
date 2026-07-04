"""GPU DMC with exact Ewald 1/r^3 (no tail correction) for one config (-ewald).

Optimizes Rmatch (VMC), fixes the crystal localization at coeff 6, then runs the
stochastic-reconfiguration DMC with the Ewald potential.  Because Ewald is exact,
there is NO tail correction: energy_tail_corrected == energy_raw.  Finite-size
extrapolation (E_th + C/sqrt(N)) is still done downstream.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from dipoles2d.cli import _settings
from dipoles2d.config import load_yaml, system_from_config
from dipoles2d.dmc import DMCSettings
from dipoles2d.dmc_gpu_ewald import run_dmc_ewald
from dipoles2d.results import write_json
from dipoles2d.trial import make_trial
from dipoles2d.vmc_gpu import optimize_from_config

REF_GAS_N = 64
REF_SOLID_SHAPE = [7, 8]


def main() -> int:
    ap = argparse.ArgumentParser(prog="run_gpu-ewald")
    ap.add_argument("config")
    ap.add_argument("--output", required=True)
    ap.add_argument("--progress-every", type=int, default=0)
    args = ap.parse_args()

    config = load_yaml(args.config)
    name = str(config.get("name", Path(args.config).stem))
    phase = str(config["phase"]); density = float(config["density"])
    box, lattice, n_particles = system_from_config(config)
    settings = _settings(DMCSettings, config.get("dmc", {}))
    eta_scale = float(config.get("ewald", {}).get("eta_scale", 6.0))
    g_shells = int(config.get("ewald", {}).get("g_shells", 8))

    ref_cfg = {"phase": phase, "density": density, "varopt": config.get("varopt", {})}
    if phase == "gas":
        ref_cfg["n_particles"] = REF_GAS_N
    else:
        ref_cfg["lattice_shape"] = REF_SOLID_SHAPE
    ref_box, _, _ = system_from_config(ref_cfg)
    t_opt = time.time(); opt = optimize_from_config(ref_cfg); opt_seconds = time.time() - t_opt

    rmatch_phys = opt.match_distance_fraction * ref_box.cutoff_length
    job_fraction = min(max(rmatch_phys / box.cutoff_length, 0.02), 0.45)
    sites = lattice.sites if lattice is not None else None
    trial = make_trial(phase=phase, box=box, match_distance_fraction=job_fraction,
                       alpha=opt.alpha if phase == "solid" else 0.0, sites=sites)

    t_dmc = time.time()
    res = run_dmc_ewald(trial, density=density, phase=phase, n_particles=n_particles,
                        settings=settings, sites=sites, eta_scale=eta_scale,
                        g_shells=g_shells, progress_every=args.progress_every)
    dmc_seconds = time.time() - t_dmc

    record = {
        "name": name, "config_path": str(args.config),
        "phase": phase, "density": density, "n_particles": n_particles,
        "energy_raw": res.energy_mean, "energy_stderr": res.energy_stderr,
        "tail_correction": 0.0,                       # Ewald is exact -> no tail
        "energy_tail_corrected": res.energy_mean,
        "n_blocks": int(res.block_energies.size),
        "ess_mean": float(res.effective_sample_size.mean()),
        "backend": "gpu", "pipeline": "ewald",
        "interaction": "ewald_1_over_r3",
        "ewald": {"eta_scale": eta_scale, "g_shells": g_shells},
        "opt": {"match_distance_fraction_job": job_fraction, "alpha": opt.alpha},
        "block_energies": res.block_energies.tolist(),
        "opt_seconds": opt_seconds, "dmc_seconds": dmc_seconds,
        "settings": {f: getattr(settings, f) for f in
                     ("walkers", "steps", "equilibration", "block_size",
                      "time_step", "seed", "max_log_weight")},
    }
    write_json(args.output, record)
    print(f"{name}: E/N(Ewald,no tail)={res.energy_mean:.8g} +/- {res.energy_stderr:.2g}  "
          f"[opt {opt_seconds:.0f}s + dmc {dmc_seconds:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
