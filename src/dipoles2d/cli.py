"""Command-line interface for the reproduction workflow."""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import estimate_transition, finite_size_extrapolate
from .config import load_yaml, system_from_config, trial_from_config
from .dmc import DMCSettings, run_dmc
from .estimators import (
    condensate_fraction_from_plateau,
    estimate_obdm,
    extrapolate_obdm,
)
from .initial import make_initial_positions
from .results import (
    dmc_result_record,
    read_json,
    thermodynamic_rows_to_dicts,
    write_csv,
    write_json,
)
from .trial import make_trial
from .vmc import VMCSettings, metropolis_walk


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dipoles2d")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run one DMC YAML config")
    run_parser.add_argument("config")
    run_parser.add_argument("--output", required=True)
    run_parser.add_argument("--snapshots-output")
    run_parser.set_defaults(func=_cmd_run)

    vmc_parser = subparsers.add_parser("vmc", help="run one VMC calculation")
    vmc_parser.add_argument("config")
    vmc_parser.add_argument("--output", required=True)
    vmc_parser.set_defaults(func=_cmd_vmc)

    opt_parser = subparsers.add_parser("optimize", help="scan trial parameters with VMC")
    opt_parser.add_argument("config")
    opt_parser.add_argument("--output", required=True)
    opt_parser.set_defaults(func=_cmd_optimize)

    obdm_parser = subparsers.add_parser("obdm", help="estimate Fig. 4 condensate fraction")
    obdm_parser.add_argument("config")
    obdm_parser.add_argument("--output", required=True)
    obdm_parser.add_argument("--summary-output")
    obdm_parser.set_defaults(func=_cmd_obdm)

    analyze_parser = subparsers.add_parser("analyze", help="finite-size and transition analysis")
    analyze_parser.add_argument("inputs", nargs="+", help="DMC JSON files or directories")
    analyze_parser.add_argument("--output-dir", required=True)
    analyze_parser.add_argument("--bootstrap", type=int, default=1000)
    analyze_parser.set_defaults(func=_cmd_analyze)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


def _cmd_run(args: argparse.Namespace) -> None:
    config = load_yaml(args.config)
    name = str(config.get("name", Path(args.config).stem))
    box, lattice, n_particles = system_from_config(config)
    trial = trial_from_config(config)
    settings = _settings(DMCSettings, config.get("dmc", {}))
    result = run_dmc(
        trial,
        density=float(config["density"]),
        phase=str(config["phase"]),
        n_particles=n_particles,
        settings=settings,
        sites=lattice.sites if lattice is not None else None,
    )
    record = dmc_result_record(result, name=name, config_path=str(args.config))
    write_json(args.output, record)

    snapshots_path = args.snapshots_output
    if snapshots_path is None and result.snapshots is not None:
        snapshots_path = str(Path(args.output).with_suffix(".snapshots.npz"))
    if snapshots_path is not None:
        np.savez_compressed(
            snapshots_path,
            snapshots=result.snapshots if result.snapshots is not None else np.empty((0,)),
            final_walkers=result.final_walkers,
            box_lengths=box.lengths,
        )

    print(
        f"{name}: E/N={record['energy_raw']:.8g} +/- {record['energy_stderr']:.2g}, "
        f"tail-corrected={record['energy_tail_corrected']:.8g}"
    )


def _cmd_vmc(args: argparse.Namespace) -> None:
    config = load_yaml(args.config)
    box, lattice, n_particles = system_from_config(config)
    trial = trial_from_config(config)
    settings = _settings(VMCSettings, config.get("vmc", {}))
    rng = np.random.default_rng(settings.seed)
    initial = make_initial_positions(
        phase=str(config["phase"]),
        box=box,
        rng=rng,
        n_particles=n_particles,
        sites=lattice.sites if lattice is not None else None,
    )
    result = metropolis_walk(trial, initial, settings)
    write_json(
        args.output,
        {
            "name": str(config.get("name", Path(args.config).stem)),
            "phase": str(config["phase"]),
            "density": float(config["density"]),
            "n_particles": n_particles,
            "energy_raw": result.energy_mean,
            "energy_stderr": result.energy_stderr,
            "acceptance": result.acceptance,
        },
    )
    print(f"VMC E/N(total units, not divided by N)={result.energy_mean:.8g}")


def _cmd_optimize(args: argparse.Namespace) -> None:
    base = load_yaml(args.config)
    opt = dict(base.get("optimization", {}))
    match_grid = opt.get("match_distance_fractions", [base.get("trial", {}).get("match_distance_fraction", 0.25)])
    alpha_grid = opt.get("alphas", [base.get("trial", {}).get("alpha", 0.0)])
    if base["phase"] == "gas":
        alpha_grid = [0.0]
    vmc_settings = _settings(VMCSettings, opt.get("vmc", base.get("vmc", {})))

    rows = []
    for match_fraction in match_grid:
        for alpha in alpha_grid:
            config = copy.deepcopy(base)
            config.setdefault("trial", {})
            config["trial"]["match_distance_fraction"] = float(match_fraction)
            if config["phase"] == "solid":
                config["trial"]["alpha"] = float(alpha)
            box, lattice, n_particles = system_from_config(config)
            trial = trial_from_config(config)
            rng = np.random.default_rng(vmc_settings.seed)
            initial = make_initial_positions(
                phase=str(config["phase"]),
                box=box,
                rng=rng,
                n_particles=n_particles,
                sites=lattice.sites if lattice is not None else None,
            )
            result = metropolis_walk(trial, initial, vmc_settings)
            rows.append(
                {
                    "match_distance_fraction": float(match_fraction),
                    "alpha": float(alpha),
                    "energy": result.energy_mean,
                    "stderr": result.energy_stderr,
                    "acceptance": result.acceptance,
                }
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["match_distance_fraction", "alpha", "energy", "stderr", "acceptance"],
        )
        writer.writeheader()
        writer.writerows(rows)
    best = min(rows, key=lambda row: row["energy"])
    print(
        "best VMC trial: "
        f"Rmatch/L={best['match_distance_fraction']}, alpha={best['alpha']}, "
        f"E={best['energy']:.8g}"
    )


def _cmd_obdm(args: argparse.Namespace) -> None:
    config = load_yaml(args.config)
    if config["phase"] != "gas":
        raise ValueError("OBDM/condensate fraction configs must use phase: gas.")
    box, _, n_particles = system_from_config(config)
    trial = trial_from_config(config)
    dmc_settings = _settings(DMCSettings, config.get("dmc", {}))
    if dmc_settings.sample_stride <= 0:
        dmc_settings = DMCSettings(**{**_asdict_settings(dmc_settings), "sample_stride": 10})
    dmc_result = run_dmc(
        trial,
        density=float(config["density"]),
        phase="gas",
        n_particles=n_particles,
        settings=dmc_settings,
    )
    dmc_samples = (
        dmc_result.snapshots
        if dmc_result.snapshots is not None
        else dmc_result.final_walkers.reshape(1, *dmc_result.final_walkers.shape)
    )

    obdm_cfg = dict(config.get("obdm", {}))
    radii = np.linspace(0.0, 0.5 * box.cutoff_length, int(obdm_cfg.get("n_radii", 14)))
    mixed = estimate_obdm(
        dmc_samples,
        trial,
        radii,
        n_directions=int(obdm_cfg.get("n_directions", 8)),
        particles_per_sample=int(obdm_cfg.get("particles_per_sample", 4)),
        seed=int(obdm_cfg.get("seed", 2468)),
        max_samples=obdm_cfg.get("max_samples"),
    )

    vmc_settings = _settings(VMCSettings, obdm_cfg.get("vmc", config.get("vmc", {})))
    initial = make_initial_positions(
        phase="gas",
        box=box,
        rng=np.random.default_rng(vmc_settings.seed),
        n_particles=n_particles,
    )
    vmc_result = metropolis_walk(trial, initial, vmc_settings)
    if vmc_result.samples is None:
        raise ValueError("VMC settings produced no samples for OBDM.")
    variational = estimate_obdm(
        vmc_result.samples,
        trial,
        radii,
        n_directions=int(obdm_cfg.get("n_directions", 8)),
        particles_per_sample=int(obdm_cfg.get("particles_per_sample", 4)),
        seed=int(obdm_cfg.get("seed", 2468)) + 1,
        max_samples=obdm_cfg.get("max_samples"),
    )
    extrapolated = extrapolate_obdm(mixed, variational)
    n0, n0_err = condensate_fraction_from_plateau(
        extrapolated,
        min_radius_fraction=float(obdm_cfg.get("plateau_min_radius_fraction", 0.7)),
    )

    rows = []
    for idx, radius in enumerate(radii):
        rows.append(
            {
                "density": float(config["density"]),
                "radius": float(radius),
                "g1_mixed": float(mixed.values[idx]),
                "g1_mixed_stderr": float(mixed.stderrs[idx]),
                "g1_vmc": float(variational.values[idx]),
                "g1_vmc_stderr": float(variational.stderrs[idx]),
                "g1_extrapolated": float(extrapolated.values[idx]),
                "g1_extrapolated_stderr": float(extrapolated.stderrs[idx]),
            }
        )
    write_csv(
        args.output,
        rows,
        [
            "density",
            "radius",
            "g1_mixed",
            "g1_mixed_stderr",
            "g1_vmc",
            "g1_vmc_stderr",
            "g1_extrapolated",
            "g1_extrapolated_stderr",
        ],
    )
    summary = {
        "density": float(config["density"]),
        "n_particles": n_particles,
        "condensate_fraction": n0,
        "condensate_fraction_stderr": n0_err,
        "plateau_min_radius_fraction": float(obdm_cfg.get("plateau_min_radius_fraction", 0.7)),
    }
    if args.summary_output is not None:
        write_json(args.summary_output, summary)
    print(f"n0/n={n0:.6g} +/- {n0_err:.2g}")


def _cmd_analyze(args: argparse.Namespace) -> None:
    records = _collect_records(args.inputs)
    rows = finite_size_extrapolate(records)
    estimate = estimate_transition(rows, n_bootstrap=args.bootstrap)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        out_dir / "thermodynamic_energies.csv",
        thermodynamic_rows_to_dicts(rows),
        ["phase", "density", "energy", "stderr", "slope", "n_points"],
    )
    write_json(
        out_dir / "transition.json",
        {
            "critical_density": estimate.critical_density,
            "stderr": estimate.stderr,
            "ci68": estimate.ci68,
            "ci95": estimate.ci95,
            "gas_params": estimate.gas_params.tolist(),
            "solid_params": estimate.solid_params.tolist(),
        },
    )
    print(
        f"critical n r0^2 = {estimate.critical_density:.6g} +/- {estimate.stderr:.2g}"
    )


def _collect_records(inputs: list[str]) -> list[dict[str, Any]]:
    records = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            candidates = sorted(path.glob("*.json"))
        else:
            candidates = [path]
        for candidate in candidates:
            payload = read_json(candidate)
            if {"phase", "density", "n_particles", "energy_tail_corrected"} <= payload.keys():
                records.append(payload)
    if not records:
        raise ValueError("No DMC result JSON files were found.")
    return records


def _settings(cls: type, data: dict[str, Any]) -> Any:
    allowed = {field.name for field in fields(cls)}
    filtered = {key: value for key, value in dict(data).items() if key in allowed}
    return cls(**filtered)


def _asdict_settings(settings: DMCSettings) -> dict[str, Any]:
    return {field.name: getattr(settings, field.name) for field in fields(DMCSettings)}


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
