"""Presentation plots for each finished run: (1) a transition zoom showing the
cusp / hysteresis, and (2) a full-range zoom-out (paper Fig.1 style, E/N divided
by (n r0^2)^{3/2}) showing all points.  Both overlay the published Astrakharchik
et al. (PRL 98, 060405, 2007) EoS ground state (lower of gas/crystal branches)
as a black dashed line.

Uses the repo's validated analysis (finite_size_extrapolate + fit_equation_of_state
+ locate_crossing), so the transition numbers match the reported values.
"""
from __future__ import annotations
import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dipoles2d.analysis import (finite_size_extrapolate, fit_equation_of_state,
                                energy_model, locate_crossing)

OUT = Path("presentation"); OUT.mkdir(exist_ok=True)

# Published Astrakharchik 2007 EoS fit (units hbar^2/(M r0^2)); arXiv cond-mat/0608246.
A_GAS = np.array([4.536, 4.38, 1.2])
A_SOLID = np.array([4.43, 4.80, 2.5])
A_XC = 290.0


def astra_lower(x):
    x = np.asarray(x, float)
    return np.minimum(energy_model(x, *A_GAS), energy_model(x, *A_SOLID))


RUNS = [
    ("results/gpu_g2unity-stochrcfg", "g2unity-stochrcfg", "SR-DMC, g2=1 tail, near-square cells"),
    ("results/gpu_ewald",             "ewald",             "exact Ewald 1/r^3, no tail, near-square cells"),
    ("results/gpu_ewald-distorted",   "ewald-distorted",   "exact Ewald 1/r^3, distorted nx=ny cells"),
    ("results/gpu_prod-baseline",     "prod-baseline",     "first production run"),
    ("results/gpu_varopt",            "varopt",            "variationally optimized trial"),
]


def load_records(d):
    recs = []
    for f in glob.glob(f"{d}/*.json"):
        try:
            recs.append(json.load(open(f)))
        except Exception:
            pass
    return recs


for d, name, desc in RUNS:
    rows = finite_size_extrapolate(load_records(d))
    gas = {r.density: r for r in rows if r.phase == "gas"}
    sol = {r.density: r for r in rows if r.phase == "solid"}
    if len(gas) < 3 or len(sol) < 3:
        print(f"skip {name}: gas={len(gas)} solid={len(sol)}"); continue
    gp, _ = fit_equation_of_state(rows, "gas")
    sp, _ = fit_equation_of_state(rows, "solid")
    xmin = min(min(gas), min(sol)); xmax = max(max(gas), max(sol))
    try:
        xc = locate_crossing(gp, sp, bracket=(xmin, xmax))
    except ValueError:
        xc = None

    # ---------- (1) transition zoom: cusp / hysteresis (relative to gas fit) ----------
    if xc is not None:
        w = max(80.0, 0.32 * (xmax - xmin))
        xlo, xhi = max(xmin, xc - w), min(xmax, xc + w)
    else:
        xlo, xhi = xmin, xmax
    grid = np.linspace(xlo, xhi, 400)
    ref = energy_model(grid, *gp)
    fig, ax = plt.subplots(figsize=(7.4, 5.1))
    gas_line = energy_model(grid, *gp) - ref
    sol_line = energy_model(grid, *sp) - ref
    if xc is not None and xlo < xc < xhi:
        st = grid <= xc
        ax.plot(grid[st],  gas_line[st],  "-",  color="tab:blue", lw=2.4, label="gas / superfluid (ground state)")
        ax.plot(grid[~st], gas_line[~st], "--", color="tab:blue", lw=1.4, alpha=.7, label="gas (metastable)")
        ax.plot(grid[~st], sol_line[~st], "-",  color="tab:red",  lw=2.4, label="crystal (ground state)")
        ax.plot(grid[st],  sol_line[st],  "--", color="tab:red",  lw=1.4, alpha=.7, label="crystal (metastable)")
        ax.plot(grid, np.minimum(gas_line, sol_line), color="k", lw=3.0, alpha=.15, zorder=0)
        ax.axvline(xc, ls=":", color="k", lw=1.3)
        ax.annotate(f"$n r_0^2 = {xc:.0f}$", (xc, 1), xytext=(6, -14), textcoords="offset points",
                    xycoords=("data", "axes fraction"), fontsize=12, fontweight="bold")
    ax.plot(grid, astra_lower(grid) - ref, "--", color="k", lw=1.8, label="Astrakharchik fit (lower branch)")
    for pts, col, mk in ((gas, "tab:blue", "o"), (sol, "tab:red", "s")):
        xp = np.array([x for x in sorted(pts) if xlo <= x <= xhi])
        if len(xp):
            yp = np.array([pts[x].energy for x in xp]) - energy_model(xp, *gp)
            ep = np.array([pts[x].stderr for x in xp])
            ax.errorbar(xp, yp, yerr=ep, fmt=mk, color=col, ms=6, capsize=3, zorder=5)
    ax.set_xlabel(r"interaction strength  $n r_0^2$", fontsize=12)
    ax.set_ylabel(r"$E/N - E^{\rm gas\,fit}/N$   [$\hbar^2/mr_0^2$]", fontsize=12)
    xc_s = f"{xc:.0f}" if xc is not None else "none"
    ax.set_title(f"{name}  —  transition zoom, $n r_0^2$ = {xc_s}\n({desc})", fontsize=12)
    ax.legend(fontsize=8, loc="best"); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(OUT / f"{name}_transition.png", dpi=150); plt.close(fig)

    # ---------- (2) full zoom-out: paper Fig.1 style, E/N / (n r0^2)^{3/2} ----------
    fig, ax = plt.subplots(figsize=(7.6, 5.1))
    xf = np.linspace(0.96 * xmin, 1.03 * xmax, 500)
    ax.plot(xf, energy_model(xf, *gp) / xf ** 1.5, "-", color="tab:blue", lw=2, label="gas fit (this run)")
    ax.plot(xf, energy_model(xf, *sp) / xf ** 1.5, "-", color="tab:red",  lw=2, label="crystal fit (this run)")
    ax.plot(xf, astra_lower(xf) / xf ** 1.5, "--", color="k", lw=1.9, label="Astrakharchik fit (lower branch)")
    for pts, col, mk, lab in ((gas, "tab:blue", "o", "gas data"), (sol, "tab:red", "s", "crystal data")):
        xp = np.array(sorted(pts))
        yp = np.array([pts[x].energy for x in xp]) / xp ** 1.5
        ep = np.array([pts[x].stderr for x in xp]) / xp ** 1.5
        ax.errorbar(xp, yp, yerr=ep, fmt=mk, color=col, ms=6, capsize=3, zorder=5, label=lab)
    if xc is not None:
        ax.axvline(xc, ls=":", color="k", lw=1.2)
        ax.annotate(f"ours: {xc:.0f}", (xc, 0.02), xycoords=("data", "axes fraction"),
                    xytext=(4, 0), textcoords="offset points", fontsize=9)
    ax.axvline(A_XC, ls=":", color="0.5", lw=1.2)
    ax.annotate("paper: 290", (A_XC, 0.10), xycoords=("data", "axes fraction"),
                xytext=(4, 0), textcoords="offset points", fontsize=9, color="0.4")
    ax.set_xlabel(r"interaction strength  $n r_0^2$", fontsize=12)
    ax.set_ylabel(r"$E/N \,/\, (n r_0^2)^{3/2}$", fontsize=12)
    ax.set_title(f"{name}  —  full EoS vs Astrakharchik\n({desc})", fontsize=12)
    ax.legend(fontsize=8, loc="best"); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(OUT / f"{name}_full.png", dpi=150); plt.close(fig)
    print(f"{name:26s} xc={xc_s:>4s}  -> {name}_transition.png + {name}_full.png")
