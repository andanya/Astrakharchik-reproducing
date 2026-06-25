"""YAML configuration loading and construction helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .geometry import Box, Lattice, infer_triangular_shape, square_box, triangular_lattice
from .trial import TrialWavefunction, make_trial


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a YAML mapping.")
    return data


def system_from_config(config: dict[str, Any]) -> tuple[Box, Lattice | None, int]:
    phase = str(config["phase"])
    density = float(config["density"])
    if phase == "gas":
        n_particles = int(config["n_particles"])
        return square_box(n_particles, density), None, n_particles
    if phase == "solid":
        if "lattice_shape" in config:
            nx, ny = [int(v) for v in config["lattice_shape"]]
        else:
            nx, ny = infer_triangular_shape(int(config["n_particles"]))
        lattice = triangular_lattice(nx, ny, density)
        return lattice.box, lattice, int(lattice.sites.shape[0])
    raise ValueError("phase must be 'gas' or 'solid'.")


def trial_from_config(config: dict[str, Any]) -> TrialWavefunction:
    box, lattice, _ = system_from_config(config)
    trial_cfg = dict(config.get("trial", {}))
    match_fraction = float(trial_cfg.get("match_distance_fraction", 0.25))
    if config["phase"] == "solid":
        if lattice is None:  # pragma: no cover - guarded by system_from_config
            raise ValueError("solid config did not produce a lattice.")
        alpha = float(trial_cfg.get("alpha", 2.0 / lattice.spacing**2))
        return make_trial(
            phase="solid",
            box=box,
            match_distance_fraction=match_fraction,
            alpha=alpha,
            sites=lattice.sites,
        )
    return make_trial(
        phase="gas",
        box=box,
        match_distance_fraction=match_fraction,
    )

