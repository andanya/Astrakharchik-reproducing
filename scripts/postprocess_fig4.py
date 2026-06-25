#!/usr/bin/env python
"""Thermodynamic extrapolation and plot for the Fig. 4 condensate fraction."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="+", help="OBDM summary JSON files")
    parser.add_argument("--csv-output", required=True)
    parser.add_argument("--plot-output", required=True)
    parser.add_argument("--scaling", choices=["inverse_n", "inverse_sqrt_n"], default="inverse_n")
    args = parser.parse_args()

    grouped: dict[float, list[dict]] = defaultdict(list)
    for item in args.summaries:
        with Path(item).open("r", encoding="utf-8") as fh:
            row = json.load(fh)
        grouped[float(row["density"])].append(row)

    rows = []
    for density, items in sorted(grouped.items()):
        ns = np.array([float(item["n_particles"]) for item in items])
        values = np.array([float(item["condensate_fraction"]) for item in items])
        errors = np.array([float(item.get("condensate_fraction_stderr", np.nan)) for item in items])
        x = 1.0 / ns if args.scaling == "inverse_n" else 1.0 / np.sqrt(ns)
        if len(items) == 1:
            value = values[0]
            stderr = errors[0]
            slope = np.nan
        else:
            design = np.column_stack([np.ones_like(x), x])
            valid = np.isfinite(errors) & (errors > 0.0)
            weights = 1.0 / np.where(valid, errors, np.nanmedian(errors[valid])) ** 2 if np.any(valid) else np.ones_like(x)
            xtw = design.T * weights
            cov = np.linalg.pinv(xtw @ design)
            beta = cov @ (xtw @ values)
            value = beta[0]
            slope = beta[1]
            stderr = np.sqrt(max(cov[0, 0], 0.0))
        rows.append(
            {
                "density": density,
                "condensate_fraction": value,
                "stderr": stderr,
                "slope": slope,
                "n_points": len(items),
            }
        )

    Path(args.csv_output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.csv_output).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["density", "condensate_fraction", "stderr", "slope", "n_points"],
        )
        writer.writeheader()
        writer.writerows(rows)

    x = np.array([row["density"] for row in rows], dtype=float)
    y = np.array([row["condensate_fraction"] for row in rows], dtype=float)
    yerr = np.array([row["stderr"] for row in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.errorbar(x, y, yerr=yerr, fmt="s", color="black", capsize=2)
    ax.set_xscale("log")
    ax.set_xlabel(r"$n r_0^2$")
    ax.set_ylabel(r"$n_0/n$")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, which="both", lw=0.4, alpha=0.25)
    Path(args.plot_output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot_output, dpi=220)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

