#!/usr/bin/env python
"""Plot the Fig. 4 condensate fraction from OBDM summary JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="+", help="OBDM summary JSON files")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = []
    for item in args.summaries:
        with Path(item).open("r", encoding="utf-8") as fh:
            rows.append(json.load(fh))
    rows.sort(key=lambda row: row["density"])

    x = np.array([row["density"] for row in rows], dtype=float)
    y = np.array([row["condensate_fraction"] for row in rows], dtype=float)
    yerr = np.array([row["condensate_fraction_stderr"] for row in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.errorbar(x, y, yerr=yerr, fmt="s", color="black", capsize=2)
    ax.set_xscale("log")
    ax.set_xlabel(r"$n r_0^2$")
    ax.set_ylabel(r"$n_0/n$")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, which="both", lw=0.4, alpha=0.25)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

