"""Diagnostic: does the crystal DMC energy depend on the Nosanow alpha (i.e. is
the 'solid' under-localized / melting)? At a density just above the paper's
transition we run the solid DMC at several alpha and measure both the energy and
the actual Lindemann ratio of the walkers, plus the gas energy for reference.
"""
import numpy as np, cupy as cp, math
from dipoles2d.config import system_from_config
from dipoles2d.trial import make_trial
from dipoles2d.dmc import DMCSettings
from dipoles2d.dmc_gpu import run_dmc_gpu, _to_gpu_trial

DENS, SHAPE = 320.0, [12, 12]
STEPS, EQ, W, DT = 10000, 3000, 512, 6.7e-6

def lindemann(walkers, sites, lengths):
    d = walkers - sites[None]
    d = d - lengths * np.rint(d / lengths)
    r2 = np.mean(np.sum(d*d, axis=-1))           # <|r_i - site_i|^2> over walkers,particles
    spacing = math.sqrt(2.0/(math.sqrt(3.0)*DENS))
    return math.sqrt(r2)/spacing

# gas reference
cfg_g = {"phase":"gas","density":DENS,"n_particles":144,"trial":{"match_distance_fraction":0.25}}
bg,_,Ng = system_from_config(cfg_g)
tg = make_trial(phase="gas", box=bg, match_distance_fraction=0.25)
rg = run_dmc_gpu(tg, density=DENS, phase="gas", n_particles=Ng,
                 settings=DMCSettings(walkers=W,steps=STEPS,equilibration=EQ,block_size=200,time_step=DT,seed=11))
print(f"GAS   x={DENS} N={Ng}: E/N={rg.energy_mean:.1f} +/- {rg.energy_stderr:.1f}")

cfg_s = {"phase":"solid","density":DENS,"lattice_shape":SHAPE,"trial":{"match_distance_fraction":0.25}}
bs, lat, Ns = system_from_config(cfg_s)
spacing = lat.spacing
print(f"SOLID x={DENS} N={Ns}  (paper transition Lindemann=0.2306; coeff for that ~ {1.0/(2*0.2306**2):.1f})")
print(f"{'coeff':>6s} {'alpha':>9s} {'E/N':>10s} {'+/-':>6s} {'Lindemann':>10s}")
for coeff in [2.0, 4.0, 6.0, 9.4, 16.0, 32.0]:
    alpha = coeff/spacing**2
    ts = make_trial(phase="solid", box=bs, match_distance_fraction=0.25, alpha=alpha, sites=lat.sites)
    rs = run_dmc_gpu(ts, density=DENS, phase="solid", n_particles=Ns,
                     settings=DMCSettings(walkers=W,steps=STEPS,equilibration=EQ,block_size=200,time_step=DT,seed=11))
    lind = lindemann(rs.final_walkers, lat.sites, bs.lengths)
    print(f"{coeff:6.1f} {alpha:9.1f} {rs.energy_mean:10.1f} {rs.energy_stderr:6.1f} {lind:10.3f}")
