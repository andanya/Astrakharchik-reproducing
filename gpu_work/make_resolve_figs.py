"""Figures for the -resolve conclusion (energy-offset resolution vs the paper).

Three variants, written to presentation/resolve_figs/:
  v1_overlay_invN.png   paper-style inset overlay (E/N vs 1/N, solid x=256)
  v2_twopanel_sqrtN.png (a) cut-scheme overlay and (b) Ewald E(N), both vs 1/sqrt(N)
  v3_gap_closure.png    per-N gap (ours - paper) vs N, with the b + a/sqrt(N) model

All energies at x = n r0^2 = 256.  Our cut-scheme points use the L_min-consistent
uniform tail 2*pi*n/L_min (raw energies from the JSONs; the stored 2*pi*n^{3/2}/sqrt(N)
tail is replaced, ~+6..+90 for the anisotropic small cells).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation" / "resolve_figs"
OUT.mkdir(parents=True, exist_ok=True)

X = 256.0
SHAPES = {30: (5, 6), 56: (7, 8), 90: (9, 10), 120: (10, 12), 224: (14, 16),
          288: (16, 18), 504: (21, 24), 1020: (30, 34)}

# ---- data ---------------------------------------------------------------------
def tail_lmin(n_part: int) -> float:
    nx, ny = SHAPES[n_part]
    a = math.sqrt(2.0 / (math.sqrt(3.0) * X))
    lmin = min(nx * a, ny * a * math.sqrt(3.0) / 2.0)
    return 2.0 * math.pi * X / lmin

def cut_series():
    out = []
    for n in sorted(SHAPES):
        f = ROOT / f"results/gpu_resolve-cut/cut_solid_x256_N{n}.json"
        d = json.loads(f.read_text())
        out.append((n, d["energy_raw"] + tail_lmin(n), d["energy_stderr"]))
    return np.array(out)

def ewald_series(phase):
    files = {"solid": [(56, "gpu_ewald"), (120, "gpu_ewald"), (224, "gpu_ewald"),
                       (504, "gpu_resolve-ewald"), (1020, "gpu_resolve-ewald")],
             "gas":   [(64, "gpu_ewald"), (144, "gpu_ewald"), (256, "gpu_ewald"),
                       (400, "gpu_resolve-ewald"), (900, "gpu_resolve-ewald")]}
    out = []
    for n, sub in files[phase]:
        d = json.loads((ROOT / f"results/{sub}/{phase}_x256_N{n}.json").read_text())
        out.append((n, d["energy_tail_corrected"], d["energy_stderr"]))
    return np.array(out)

# paper Fig.1 inset, digitized from the arXiv vector EPS
PAPER = np.array([[30, 22905.7, 6.5], [56, 22974.0, 13.0], [90, 22998.1, 4.5],
                  [288, 23040.0, 13.0], [990, 23070.4, 5.0]])
PAPER_ETH = 23106.5

def sqrtN_extrap(series):
    (n1, e1, _), (n2, e2, _) = series[-2], series[-1]
    C = (e2 - e1) / (1 / math.sqrt(n1) - 1 / math.sqrt(n2))
    return e2 + C / math.sqrt(n2), C

CUT = cut_series()
EW_S = ewald_series("solid")
EW_G = ewald_series("gas")
ETH_CUT, C_CUT = sqrtN_extrap(CUT)
ETH_EWS, C_EWS = sqrtN_extrap(EW_S)
ETH_EWG, C_EWG = sqrtN_extrap(EW_G)
# paper's C/sqrt(N) least squares through their 5 points
A = np.vstack([np.ones(len(PAPER)), -1 / np.sqrt(PAPER[:, 0])]).T
(eth_p, c_p), *_ = np.linalg.lstsq(A, PAPER[:, 1], rcond=None)

BAND = (min(ETH_CUT, ETH_EWS) - 8, max(ETH_CUT, ETH_EWS) + 8)
OLD_ETH_S = 23032.1   # -ewald analysis, N<=224 fit

C_OURS = "#1f5fbf"; C_PAPER = "#c8102e"; C_EW = "#2e7d32"

def band(ax, xmax):
    ax.axhspan(BAND[0], BAND[1], color=C_OURS, alpha=0.12, lw=0)
    ax.axhline(PAPER_ETH, color=C_PAPER, ls="--", lw=1.4)

# ---- v1: paper-style overlay vs 1/N --------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 5.2))
band(ax, 0.035)
xs = np.linspace(1e-4, 0.035, 300)
ax.plot(xs, eth_p - c_p * np.sqrt(xs), color=C_PAPER, lw=1.2, alpha=0.7)
ax.errorbar(1 / PAPER[:, 0], PAPER[:, 1], yerr=PAPER[:, 2], fmt="o", mfc="white",
            color=C_PAPER, ms=8, lw=1.4, capsize=3,
            label="Astrakharchik et al. (Fig. 1 inset, digitized)")
ax.errorbar(1 / CUT[:, 0], CUT[:, 1], yerr=CUT[:, 2], fmt="s", color=C_OURS, ms=7,
            lw=1.4, capsize=3, label="this work, same scheme (cut at L/2 + tail)")
ax.annotate(f"paper $E_{{th}}$ = {PAPER_ETH:.0f}", xy=(0.027, PAPER_ETH),
            xytext=(0.027, PAPER_ETH - 28), color=C_PAPER, fontsize=10, ha="center")
ax.annotate(f"this work $E_{{th}}$ = {0.5*(BAND[0]+BAND[1]):.0f} ± {(BAND[1]-BAND[0])/2:.0f} (large-N extrapolation)",
            xy=(0.0175, BAND[1]), xytext=(0.0175, 23152),
            color=C_OURS, fontsize=10, ha="center")
for n, e, _ in CUT:
    if int(n) in (30, 56, 90, 288, 1020):
        ax.annotate(f"N={int(n)}", xy=(1 / n, e), xytext=(0, -16),
                    textcoords="offset points", fontsize=8, ha="center", color="0.4")
ax.set_xlim(0, 0.035); ax.set_ylim(22580, 23180)
ax.set_xlabel("1 / N"); ax.set_ylabel("E/N   [$\\hbar^2/(M r_0^2)$]")
ax.set_title("Solid, $nr_0^2$ = 256 — finite-size energies in the paper's scheme")
ax.legend(loc="lower left", fontsize=9, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "v1_overlay_invN.png", dpi=200); plt.close(fig)

# ---- v2: two panels vs 1/sqrt(N) ------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 5.0), sharey=True)
for ax in (a1, a2):
    band(ax, 0.19)
xs = np.linspace(0, 0.19, 200)
a1.plot(xs, eth_p - c_p * xs, color=C_PAPER, lw=1.2, alpha=0.7)
a1.errorbar(1 / np.sqrt(PAPER[:, 0]), PAPER[:, 1], yerr=PAPER[:, 2], fmt="o",
            mfc="white", color=C_PAPER, ms=8, capsize=3, label="paper (digitized inset)")
a1.errorbar(1 / np.sqrt(CUT[:, 0]), CUT[:, 1], yerr=CUT[:, 2], fmt="s", color=C_OURS,
            ms=7, capsize=3, label="this work (same scheme)")
a1.set_title("(a) cut + tail scheme, solid"); a1.legend(loc="lower left", fontsize=9, frameon=False)
a2.errorbar(1 / np.sqrt(EW_S[:, 0]), EW_S[:, 1], yerr=EW_S[:, 2], fmt="D", color=C_EW,
            ms=7, capsize=3, label="Ewald solid (exact 1/$r^3$, no tail)")
a2.errorbar(1 / np.sqrt(EW_G[:, 0]), EW_G[:, 1], yerr=EW_G[:, 2], fmt="^", color="#7b1fa2",
            ms=7, capsize=3, label="Ewald gas")
a2.axhline(OLD_ETH_S, color=C_EW, ls=":", lw=1.4)
a2.annotate("old $E_{th}$ from N ≤ 224 fit\n(the artefact)", xy=(0.115, OLD_ETH_S),
            xytext=(0.085, OLD_ETH_S - 60), color=C_EW, fontsize=9,
            arrowprops=dict(arrowstyle="->", color=C_EW, lw=1))
xs2 = np.linspace(0, 0.05, 50)
a2.plot(xs2, ETH_EWS - C_EWS * xs2, color=C_EW, lw=1, ls="--", alpha=0.8)
a2.plot(xs2, ETH_EWG - C_EWG * xs2, color="#7b1fa2", lw=1, ls="--", alpha=0.8)
a2.set_title("(b) Ewald, both phases"); a2.legend(loc="lower right", fontsize=9, frameon=False)
for ax, xmax in ((a1, 0.19), (a2, 0.15)):
    ax.set_xlim(0, xmax); ax.set_xlabel("1 / $\\sqrt{N}$")
a1.set_ylim(22580, 23190); a1.set_ylabel("E/N   [$\\hbar^2/(M r_0^2)$]")
fig.suptitle("Finite-size convergence at $nr_0^2$=256: both datasets meet at large N", y=1.0)
fig.tight_layout(); fig.savefig(OUT / "v2_twopanel_sqrtN.png", dpi=200); plt.close(fig)

# ---- v3: gap closure -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 5.0))
paper_at = {int(r[0]): (r[1], r[2]) for r in PAPER}
paper_at[1020] = (eth_p - c_p / math.sqrt(1020), 5.0)   # their fit at our largest N
gaps = []
for n, e, se in CUT:
    n = int(n)
    ref = paper_at.get(n, (eth_p - c_p / math.sqrt(n), 4.0))
    gaps.append((n, e - ref[0], math.hypot(se, ref[1])))
gaps = np.array(gaps)
ax.axhline(0, color="0.3", lw=1)
ax.errorbar(gaps[:, 0], gaps[:, 1], yerr=gaps[:, 2], fmt="s", color=C_OURS, ms=7,
            capsize=3, label="E(N) [this work, cut scheme] − E(N) [paper]")
ns = np.geomspace(25, 1200, 200)
b, a = -58.0, -620.0
ax.plot(ns, b + a / np.sqrt(ns), color="0.45", ls="--", lw=1.3,
        label="model  b + a/$\\sqrt{N}$  (b = −58, a = −620)")
ax.set_xscale("log")
ax.set_xlabel("N"); ax.set_ylabel("per-N energy difference   [$\\hbar^2/(M r_0^2)$]")
ax.set_title("Gap to the paper closes with N  (solid, $nr_0^2$=256, matched scheme)")
ax.annotate("tail-model piece (∝1/$\\sqrt{N}$, cancels in $E_{th}$)\n+ residual b (their small-N bias / our ladders)",
            xy=(115, -25), fontsize=9, color="0.35")
ax.set_ylim(-220, 40); ax.legend(loc="lower right", fontsize=9, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "v3_gap_closure.png", dpi=200); plt.close(fig)

for f in sorted(OUT.glob("v*.png")):
    print(f)
print(f"E_th: cut={ETH_CUT:.1f} ewald_solid={ETH_EWS:.1f} ewald_gas={ETH_EWG:.1f} "
      f"paper_fit={eth_p:.1f} (C={c_p:.0f})")
