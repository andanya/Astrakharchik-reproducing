"""JSON/CSV result helpers."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .analysis import ThermodynamicEnergy
from .dmc import DMCResult, tail_correction_per_particle


def dmc_result_record(
    result: DMCResult,
    *,
    name: str,
    config_path: str | None = None,
    include_blocks: bool = True,
) -> dict[str, Any]:
    tail = tail_correction_per_particle(result.density, result.n_particles)
    record: dict[str, Any] = {
        "name": name,
        "config_path": config_path,
        "phase": result.phase,
        "density": result.density,
        "n_particles": result.n_particles,
        "energy_raw": result.energy_mean,
        "energy_stderr": result.energy_stderr,
        "tail_correction": tail,
        "energy_tail_corrected": result.energy_mean + tail,
        "settings": asdict(result.settings),
        "n_blocks": int(result.block_energies.size),
        "ess_mean": float(np.mean(result.effective_sample_size)),
        "ess_min": float(np.min(result.effective_sample_size)),
    }
    if include_blocks:
        record["block_energies"] = result.block_energies.tolist()
    return record


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def thermodynamic_rows_to_dicts(rows: Iterable[ThermodynamicEnergy]) -> list[dict[str, Any]]:
    return [
        {
            "phase": row.phase,
            "density": row.density,
            "energy": row.energy,
            "stderr": row.stderr,
            "slope": row.slope,
            "n_points": row.n_points,
        }
        for row in rows
    ]

