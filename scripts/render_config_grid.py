#!/usr/bin/env python
"""Render production YAML grids into one config per DMC/OBDM job."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("grid")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--commands-output", required=True)
    args = parser.parse_args()

    with Path(args.grid).open("r", encoding="utf-8") as fh:
        grid = yaml.safe_load(fh)

    output_dir = Path(args.output_dir)
    results_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    commands = []
    for job in _expand_jobs(grid):
        path = output_dir / f"{job['name']}.yaml"
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(job, fh, sort_keys=False)
        if grid.get("kind", "dmc") == "obdm":
            summary = results_dir / f"{job['name']}.summary.json"
            csv = results_dir / f"{job['name']}.obdm.csv"
            commands.append(
                f"uv run dipoles2d obdm {path} --output {csv} --summary-output {summary}"
            )
        else:
            result = results_dir / f"{job['name']}.json"
            commands.append(f"uv run dipoles2d run {path} --output {result}")

    commands_path = Path(args.commands_output)
    commands_path.parent.mkdir(parents=True, exist_ok=True)
    with commands_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(commands))
        fh.write("\n")
    print(f"wrote {len(commands)} configs to {output_dir}")
    return 0


def _expand_jobs(grid: dict) -> list[dict]:
    base = dict(grid.get("base", {}))
    densities = [float(x) for x in grid["densities"]]
    jobs = []
    if grid.get("kind", "dmc") == "obdm":
        for density in densities:
            for n_particles in grid["n_particles"]:
                job = _merged(base, {})
                job["name"] = grid["name_template"].format(density=_fmt_density(density), n=n_particles)
                job["phase"] = "gas"
                job["density"] = density
                job["n_particles"] = int(n_particles)
                _apply_time_step_rule(job, grid)
                jobs.append(job)
        return jobs

    for density in densities:
        for n_particles in grid.get("gas_n_particles", []):
            job = _merged(base, grid.get("gas", {}))
            job["name"] = grid["name_template"].format(
                phase="gas", density=_fmt_density(density), n=n_particles
            )
            job["phase"] = "gas"
            job["density"] = density
            job["n_particles"] = int(n_particles)
            _apply_time_step_rule(job, grid)
            jobs.append(job)
        for shape in grid.get("solid_lattice_shapes", []):
            nx, ny = [int(v) for v in shape]
            n_particles = nx * ny
            job = _merged(base, grid.get("solid", {}))
            job["name"] = grid["name_template"].format(
                phase="solid", density=_fmt_density(density), n=n_particles
            )
            job["phase"] = "solid"
            job["density"] = density
            job["lattice_shape"] = [nx, ny]
            _apply_time_step_rule(job, grid)
            jobs.append(job)
    return jobs


def _apply_time_step_rule(job: dict, grid: dict) -> None:
    rule = grid.get("time_step_rule")
    if not rule:
        return
    n_particles = int(job.get("n_particles") or job["lattice_shape"][0] * job["lattice_shape"][1])
    density = float(job["density"])
    factor = float(rule.get("factor", 0.02))
    if rule.get("type") == "inverse_n_density_3half":
        dt = factor / (n_particles * density**1.5)
    else:
        raise ValueError(f"Unknown time-step rule {rule}")
    job.setdefault("dmc", {})
    job["dmc"]["time_step"] = float(dt)
    if "drift_clip_mean_spacing_fraction" in rule:
        mean_spacing = density**-0.5
        job["dmc"]["drift_clip"] = float(rule["drift_clip_mean_spacing_fraction"]) * mean_spacing


def _merged(base: dict, override: dict) -> dict:
    out = yaml.safe_load(yaml.safe_dump(base)) or {}
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key].update(value)
        else:
            out[key] = value
    return out


def _fmt_density(density: float) -> str:
    return str(int(density)) if density.is_integer() else str(density).replace(".", "p")


if __name__ == "__main__":
    raise SystemExit(main())

