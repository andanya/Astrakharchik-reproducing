"""GPU DMC for one config of the -resolve run (energy-offset resolution).

Two pipelines selected by the config key ``pipeline``:
  - ``ewald``: exact periodic 1/r^3 (no tail), same as run_gpu-ewald.py.
  - ``cut``:   the paper's scheme — potential truncated at r < L/2 plus the
               analytic uniform tail 2*pi*n^{3/2}/sqrt(N) (Eq. (2) with g2=n),
               so per-N energies are directly comparable to the paper's
               finite-size inset (Fig. 1, x=256 solid).

Optimizes Rmatch on a cheap reference system (as the previous runs), fixes the
crystal localization at coeff 6, then runs the validated SR DMC loop.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import dataclasses

from dipoles2d.cli import _settings
from dipoles2d.config import load_yaml, system_from_config
from dipoles2d.dmc import DMCSettings, tail_correction_per_particle
from dipoles2d.dmc_gpu import run_dmc_gpu
from dipoles2d.dmc_gpu_ewald import run_dmc_ewald
from dipoles2d.dmc_gpu_std import run_dmc_std
from dipoles2d.results import dmc_result_record, write_json
from dipoles2d.trial import make_trial
from dipoles2d.vmc_gpu import optimize_from_config

REF_GAS_N = 64
REF_SOLID_SHAPE = [7, 8]


def main() -> int:
    ap = argparse.ArgumentParser(prog="run_gpu-resolve")
    ap.add_argument("config")
    ap.add_argument("--output", required=True)
    ap.add_argument("--progress-every", type=int, default=0)
    args = ap.parse_args()

    config = load_yaml(args.config)
    name = str(config.get("name", Path(args.config).stem))
    pipeline = str(config.get("pipeline", "ewald"))
    phase = str(config["phase"]); density = float(config["density"])
    box, lattice, n_particles = system_from_config(config)
    settings = _settings(DMCSettings, config.get("dmc", {}))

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
    if pipeline == "ewald":
        eta_scale = float(config.get("ewald", {}).get("eta_scale", 6.0))
        g_shells = int(config.get("ewald", {}).get("g_shells", 8))
        res = run_dmc_ewald(trial, density=density, phase=phase,
                            n_particles=n_particles, settings=settings, sites=sites,
                            eta_scale=eta_scale, g_shells=g_shells,
                            progress_every=args.progress_every)
        dmc_seconds = time.time() - t_dmc
        record = {
            "name": name, "config_path": str(args.config),
            "phase": phase, "density": density, "n_particles": n_particles,
            "energy_raw": res.energy_mean, "energy_stderr": res.energy_stderr,
            "tail_correction": 0.0,
            "energy_tail_corrected": res.energy_mean,
            "n_blocks": int(res.block_energies.size),
            "ess_mean": float(res.effective_sample_size.mean()),
            "interaction": "ewald_1_over_r3",
            "ewald": {"eta_scale": eta_scale, "g_shells": g_shells},
            "block_energies": res.block_energies.tolist(),
            "settings": {f: getattr(settings, f) for f in
                         ("walkers", "steps", "equilibration", "block_size",
                          "time_step", "seed", "max_log_weight")},
        }
    elif pipeline == "cut_branching":
        # The paper's algorithm (Boronat-Casulleras branching, ref [11]) in the
        # paper's scheme (V cut at L/2 + analytic uniform tail), run at dt and
        # 2*dt to map the finite-time-step bias E(dt) and extrapolate dt->0.
        runs = {}
        for label, dtv in (("dt", settings.time_step), ("2dt", 2.0 * settings.time_step)):
            s2 = dataclasses.replace(settings, time_step=float(dtv))
            runs[label] = run_dmc_std(trial, density=density, phase=phase,
                                      n_particles=n_particles, settings=s2,
                                      sites=sites, potential_cutoff="half_box",
                                      progress_every=args.progress_every)
        dmc_seconds = time.time() - t_dmc
        tail = tail_correction_per_particle(density, n_particles)
        e_dt, e_2dt = runs["dt"].energy_mean, runs["2dt"].energy_mean
        record = {
            "name": name, "config_path": str(args.config),
            "phase": phase, "density": density, "n_particles": n_particles,
            "energy_raw": e_dt, "energy_stderr": runs["dt"].energy_stderr,
            "tail_correction": tail,
            "energy_tail_corrected": e_dt + tail,
            "dmc_algorithm": "branching_cut_half_box",
            "dt_extrapolation": {
                "dt": float(settings.time_step),
                "E_dt": e_dt, "E_2dt": e_2dt, "E_dt0": 2.0 * e_dt - e_2dt,
                "stderr_dt": runs["dt"].energy_stderr,
                "stderr_2dt": runs["2dt"].energy_stderr,
            },
            "population_mean": {lbl: float(r.population.mean()) for lbl, r in runs.items()},
            "pure_g2_tail_per_particle": {lbl: float(r.g2_tail_per_particle) for lbl, r in runs.items()},
            "block_energies": runs["dt"].block_energies.tolist(),
            "settings": {f: getattr(settings, f) for f in
                         ("walkers", "steps", "equilibration", "block_size",
                          "time_step", "seed", "max_log_weight")},
        }
    elif pipeline == "cut":
        res = run_dmc_gpu(trial, density=density, phase=phase,
                          n_particles=n_particles, settings=settings, sites=sites,
                          progress_every=args.progress_every,
                          potential_cutoff="half_box")
        dmc_seconds = time.time() - t_dmc
        # dmc_result_record adds the analytic g2=1 tail (2 pi n^{3/2}/sqrt(N)),
        # which is the exact complement of the r < L/2 truncation.
        record = dmc_result_record(res, name=name, config_path=str(args.config))
        record["interaction"] = "min_image_cut_half_box"
    else:
        raise SystemExit(f"unknown pipeline: {pipeline}")

    record["backend"] = "gpu"
    record["pipeline"] = f"resolve-{pipeline}"
    record["opt"] = {"match_distance_fraction_job": job_fraction, "alpha": opt.alpha}
    record["opt_seconds"] = opt_seconds
    record["dmc_seconds"] = dmc_seconds
    write_json(args.output, record)
    print(f"{name} [{pipeline}]: E/N raw={record['energy_raw']:.8g} "
          f"tail-corrected={record['energy_tail_corrected']:.8g} "
          f"+/- {record['energy_stderr']:.2g}  "
          f"[opt {opt_seconds:.0f}s + dmc {dmc_seconds:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
