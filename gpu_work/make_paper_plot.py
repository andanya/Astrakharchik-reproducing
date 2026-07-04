"""Partial-run plot for the converged -paper run (forward-walking pure g2 + dt->0).

The run is unfinished: gas has 3 densities (fit possible), solid has 2 (no fit /
no crossing yet).  Show the full EoS (E/N / (n r0^2)^{3/2} vs n r0^2) with the
available extrapolated points, a gas fit, and BOTH Astrakharchik branches, and
print the absolute-energy comparison (the point of the dt->0 run).
"""
from __future__ import annotations
import json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from dipoles2d.analysis import (finite_size_extrapolate, fit_equation_of_state,
                                energy_model)

A_GAS = np.array([4.536, 4.38, 1.2]); A_SOLID = np.array([4.43, 4.80, 2.5]); A_XC = 290.0


def rows_of(d):
    recs = [json.load(open(f)) for f in glob.glob(f"{d}/*.json")]
    return finite_size_extrapolate(recs)


rows = rows_of("results/gpu_paper")
gas = {r.density: r for r in rows if r.phase == "gas"}
sol = {r.density: r for r in rows if r.phase == "solid"}
gp, _ = fit_equation_of_state(rows, "gas")               # 3 gas densities -> OK
print(f"paper (partial): gas densities {sorted(int(x) for x in gas)}, "
      f"solid densities {sorted(int(x) for x in sol)}")
print(f"gas EoS fit a1,a2,a3 = {gp[0]:.3f}, {gp[1]:.3f}, {gp[2]:.3f}  (Astrakh. gas 4.536,4.38,1.2)")

# absolute-energy comparison vs Astrakharchik and vs the other runs' gas branch
g2 = {r.density: r for r in rows_of("results/gpu_g2unity-stochrcfg") if r.phase == "gas"}
print("\n  x   paper E/N   Astrakh gas   paper-vs-Astrakh   g2unity E/N   paper-vs-g2unity")
for x in sorted(gas):
    p = gas[x].energy; a = float(energy_model(x, *A_GAS))
    g = g2[x].energy if x in g2 else float("nan")
    print(f"{x:4.0f}  {p:9.1f}  {a:11.1f}   {100*(p-a)/a:+7.2f}%      "
          f"{g:9.1f}    {100*(p-g)/g:+7.2f}%" if x in g2 else
          f"{x:4.0f}  {p:9.1f}  {a:11.1f}   {100*(p-a)/a:+7.2f}%")

# ---- plot ----
xmin = min(min(gas), min(sol)); xmax = max(max(gas), max(sol))
xf = np.linspace(0.95 * xmin, 1.05 * xmax, 500)
xg = np.linspace(min(gas), max(gas), 200)                # gas fit only within data (3 pts = exact interp)
fig, ax = plt.subplots(figsize=(8.2, 5.6))
ax.plot(xg, energy_model(xg, *gp) / xg ** 1.5, ":", color="tab:blue", lw=1.6,
        label="gas 3-density interp (provisional)")
ax.plot(xf, energy_model(xf, *A_GAS) / xf ** 1.5, "--", color="k", lw=1.7, label="Astrakharchik gas")
ax.plot(xf, energy_model(xf, *A_SOLID) / xf ** 1.5, "-.", color="k", lw=1.7, label="Astrakharchik crystal")
for pts, col, mk, lab in ((gas, "tab:blue", "o", "gas data (dt->0, pure g2)"),
                          (sol, "tab:red", "s", "crystal data (2 densities, no fit yet)")):
    xp = np.array(sorted(pts))
    yp = np.array([pts[x].energy for x in xp]) / xp ** 1.5
    ep = np.array([pts[x].stderr for x in xp]) / xp ** 1.5
    ax.errorbar(xp, yp, yerr=ep, fmt=mk, color=col, ms=7, capsize=3, zorder=5, label=lab)
ax.axvline(A_XC, ls=":", color="0.55", lw=2.2)
ax.annotate("Astrakh.: 290", (A_XC, 0.06), xycoords=("data", "axes fraction"),
            xytext=(4, 0), textcoords="offset points", fontsize=10, color="0.4")
ax.set_xlabel(r"interaction strength  $n r_0^2$", fontsize=12)
ax.set_ylabel(r"$E/N \,/\, (n r_0^2)^{3/2}$", fontsize=12)
ax.set_title("paper (converged: forward-walking pure $g_2$ + dt$\\to$0)  —  PARTIAL 19/32\n"
             "gas: 3 densities (fit); crystal: 2 densities (no crossing yet)", fontsize=12)
ax.legend(fontsize=9, loc="best"); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig("presentation/paper_partial.png", dpi=150)
print("\nwrote presentation/paper_partial.png")
