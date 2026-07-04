"""Combined figure (presentation/DMC.png): 1 row x 4 columns.

Each column is the full EoS (zoom-out, E/N / (n r0^2)^{3/2} vs n r0^2) with the
transition zoom (cusp / hysteresis) as an INSET in the upper-right corner (which
is empty, since the main curve decreases left->right).  Columns: prod-baseline,
varopt, g2unity-stochrcfg, ewald.  Both views overlay the published Astrakharchik
EoS lower branch (black dashed); vertical markers give 'ours' vs 'Astrakh.' (290).
"""
from __future__ import annotations
import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from dipoles2d.analysis import (finite_size_extrapolate, fit_equation_of_state,
                                energy_model, locate_crossing)

OUT = Path("presentation"); OUT.mkdir(exist_ok=True)
A_GAS = np.array([4.536, 4.38, 1.2]); A_SOLID = np.array([4.43, 4.80, 2.5]); A_XC = 290.0


def astra_lower(x):
    x = np.asarray(x, float)
    return np.minimum(energy_model(x, *A_GAS), energy_model(x, *A_SOLID))


COLUMNS = [
    ("results/gpu_prod-baseline",     "prod-baseline",     "fixed trial, anisotropic cell"),
    ("results/gpu_varopt",            "varopt",            "optimized trial, anisotropic cell"),
    ("results/gpu_g2unity-stochrcfg", "g2unity-stochrcfg", "SR-DMC, g2=1 tail, near-square"),
    ("results/gpu_ewald",             "ewald",             "exact Ewald 1/r^3, no tail"),
]


def load(d):
    out = []
    for f in glob.glob(f"{d}/*.json"):
        try:
            out.append(json.load(open(f)))
        except Exception:
            pass
    return out


def fit(d):
    rows = finite_size_extrapolate(load(d))
    gas = {r.density: r for r in rows if r.phase == "gas"}
    sol = {r.density: r for r in rows if r.phase == "solid"}
    gp, _ = fit_equation_of_state(rows, "gas"); sp, _ = fit_equation_of_state(rows, "solid")
    xmin = min(min(gas), min(sol)); xmax = max(max(gas), max(sol))
    try:
        xc = locate_crossing(gp, sp, bracket=(xmin, xmax))
    except ValueError:
        xc = None
    return gas, sol, gp, sp, xmin, xmax, xc


def _mark_transitions(ax, xc, text=True, fs=8.5):
    ax.axvline(A_XC, ls=":", color="0.55", lw=2.2)
    if xc is not None:
        ax.axvline(xc, ls=":", color="k", lw=2.4)
    if text:
        ax.annotate("Astrakh.: 290", (A_XC, 0.11), xycoords=("data", "axes fraction"),
                    xytext=(3, 0), textcoords="offset points", fontsize=fs, color="0.4")
        if xc is not None:
            ax.annotate(f"ours: {xc:.0f}", (xc, 0.02), xycoords=("data", "axes fraction"),
                        xytext=(3, 0), textcoords="offset points", fontsize=fs, color="k")


def draw_full(ax, s):
    gas, sol, gp, sp, xmin, xmax, xc = s
    xf = np.linspace(0.96 * xmin, 1.03 * xmax, 500)
    ax.plot(xf, energy_model(xf, *gp) / xf ** 1.5, "-", color="tab:blue", lw=2)
    ax.plot(xf, energy_model(xf, *sp) / xf ** 1.5, "-", color="tab:red", lw=2)
    ax.plot(xf, energy_model(xf, *A_GAS) / xf ** 1.5, "--", color="k", lw=1.7)
    ax.plot(xf, energy_model(xf, *A_SOLID) / xf ** 1.5, "--", color="k", lw=1.7)
    for pts, col, mk in ((gas, "tab:blue", "o"), (sol, "tab:red", "s")):
        xp = np.array(sorted(pts))
        yp = np.array([pts[x].energy for x in xp]) / xp ** 1.5
        ep = np.array([pts[x].stderr for x in xp]) / xp ** 1.5
        ax.errorbar(xp, yp, yerr=ep, fmt=mk, color=col, ms=5, capsize=2.5, zorder=5)
    _mark_transitions(ax, xc)
    ax.grid(alpha=.25)


def draw_zoom_inset(ax, s):
    gas, sol, gp, sp, xmin, xmax, xc = s
    if xc is not None:
        w = max(80.0, 0.32 * (xmax - xmin)); xlo, xhi = max(xmin, xc - w), min(xmax, xc + w)
    else:
        xlo, xhi = xmin, xmax
    grid = np.linspace(xlo, xhi, 400); ref = energy_model(grid, *gp)
    gl = energy_model(grid, *gp) - ref; sl = energy_model(grid, *sp) - ref
    span = [gl, sl]
    if xc is not None and xlo < xc < xhi:
        st = grid <= xc
        ax.plot(grid[st], gl[st], "-", color="tab:blue", lw=1.8)
        ax.plot(grid[~st], gl[~st], "--", color="tab:blue", lw=1.1, alpha=.7)
        ax.plot(grid[~st], sl[~st], "-", color="tab:red", lw=1.8)
        ax.plot(grid[st], sl[st], "--", color="tab:red", lw=1.1, alpha=.7)
        ax.plot(grid, np.minimum(gl, sl), color="k", lw=2.4, alpha=.15, zorder=0)
    astra_line = astra_lower(grid) - ref          # lower branch only, keeps its cusp at 290
    ax.plot(grid, astra_line, "--", color="k", lw=1.4)
    span.append(astra_line)                       # include so the inset zooms out to show the cusp
    for pts, col, mk in ((gas, "tab:blue", "o"), (sol, "tab:red", "s")):
        xp = np.array([x for x in sorted(pts) if xlo <= x <= xhi])
        if len(xp):
            yp = np.array([pts[x].energy for x in xp]) - energy_model(xp, *gp)
            ax.errorbar(xp, yp, yerr=np.array([pts[x].stderr for x in xp]),
                        fmt=mk, color=col, ms=3.5, capsize=2, lw=1, zorder=5)
            span.append(yp)
    _mark_transitions(ax, xc if (xc is not None and xlo < xc < xhi) else None, text=False)
    # frame the cusp (ignore the far-above Astrakhchik band so the crossing stays large)
    lo = min(a.min() for a in span); hi = max(a.max() for a in span); pad = 0.18 * (hi - lo + 1e-9)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(xlo, xhi)
    ax.tick_params(labelsize=7, length=2)
    ax.set_title("transition zoom", fontsize=8)
    ax.grid(alpha=.2)


fig, axes = plt.subplots(1, 4, figsize=(22, 6.3), constrained_layout=True)
for j, (d, name, desc) in enumerate(COLUMNS):
    s = fit(d); xc = s[-1]; ax = axes[j]
    draw_full(ax, s)
    ax.set_title(f"{name}\n{desc}   —   $n r_0^2$ = {xc:.0f}", fontsize=12)
    ax.set_xlabel(r"$n r_0^2$", fontsize=11)
    ins = ax.inset_axes([0.55, 0.55, 0.43, 0.42])
    draw_zoom_inset(ins, s)
axes[0].set_ylabel(r"$E/N \,/\, (n r_0^2)^{3/2}$", fontsize=12)

handles = [
    Line2D([], [], color="tab:blue", marker="o", lw=2, label="gas / superfluid branch"),
    Line2D([], [], color="tab:red", marker="s", lw=2, label="crystal branch"),
    Line2D([], [], color="tab:blue", ls="--", lw=1.2, label="metastable (inset)"),
    Line2D([], [], color="k", ls="--", lw=1.7, label="Astrakharchik fit (both branches; inset: lower only)"),
    Line2D([], [], color="k", ls=":", lw=2.4, label="ours transition"),
    Line2D([], [], color="0.55", ls=":", lw=2.2, label="Astrakh. transition (290)"),
]
fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=10, frameon=True,
           bbox_to_anchor=(0.5, -0.04))
fig.suptitle("DMC: 2D dipole gas–crystal transition — method progression (left → right); "
             "main: full EoS vs Astrakharchik, inset: transition zoom (cusp / hysteresis)",
             fontsize=13)
fig.savefig(OUT / "DMC.png", dpi=140, bbox_inches="tight")
print("wrote", OUT / "DMC.png")
