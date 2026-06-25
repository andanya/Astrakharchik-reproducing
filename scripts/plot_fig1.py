#!/usr/bin/env python
"""Plot the Fig. 1 energy curves from postprocessed DMC JSON files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dipoles2d.analysis import (
    energy_model,
    fit_equation_of_state,
    finite_size_extrapolate,
    scaled_fig1_energy,
)
from dipoles2d.cli import _collect_records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", help="DMC JSON files or result directories")
    parser.add_argument("--output", required=True)
    parser.add_argument("--with-fit", action="store_true", help="overlay fits inferred from the input data")
    args = parser.parse_args()

    records = _collect_records(args.inputs)
    rows = finite_size_extrapolate(records)
    fig, ax = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)

    for phase, marker, color, label in [
        ("gas", "s", "tab:blue", "gas / superfluid"),
        ("solid", "o", "tab:red", "Wigner crystal"),
    ]:
        selected = [row for row in rows if row.phase == phase]
        if not selected:
            continue
        x = np.array([row.density for row in selected])
        y = scaled_fig1_energy(x, np.array([row.energy for row in selected]))
        yerr = np.array([row.stderr for row in selected]) / x**1.5
        ax.errorbar(x, y, yerr=yerr, fmt=marker, color=color, label=label, capsize=2)

    if args.with_fit:
        densities = np.array([row.density for row in rows], dtype=float)
        x_grid = np.geomspace(float(np.min(densities)), float(np.max(densities)), 400)
        for phase, color, label in [
            ("gas", "tab:blue", "gas fit"),
            ("solid", "tab:red", "crystal fit"),
        ]:
            try:
                params, _ = fit_equation_of_state(rows, phase)
            except ValueError:
                continue
            ax.plot(
                x_grid,
                scaled_fig1_energy(x_grid, energy_model(x_grid, *params)),
                color=color,
                alpha=0.45,
                lw=1.5,
                label=label,
            )

    ax.set_xscale("log")
    ax.set_xlabel(r"$n r_0^2$")
    ax.set_ylabel(r"$(E/N) / (n r_0^2)^{3/2}$")
    ax.legend(frameon=False)
    ax.grid(True, which="both", lw=0.4, alpha=0.25)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
