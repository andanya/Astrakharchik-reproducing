"""Check gas-phase DMC population health (ess) with the lattice init."""
import numpy as np
from dipoles2d.config import system_from_config, trial_from_config
from dipoles2d.dmc import DMCSettings
from dipoles2d.dmc_gpu import run_dmc_gpu


def run(density, N, dt, walkers=1024, steps=5000, eq=2000):
    cfg = {"phase": "gas", "density": float(density), "n_particles": int(N),
           "trial": {"match_distance_fraction": 0.25}}
    box, lattice, n = system_from_config(cfg)
    trial = trial_from_config(cfg)
    s = DMCSettings(walkers=walkers, steps=steps, equilibration=eq,
                    block_size=max(10, (steps - eq)//20), time_step=dt,
                    seed=7, max_log_weight=35.0)
    res = run_dmc_gpu(trial, density=float(density), phase="gas",
                      n_particles=n, settings=s, progress_every=1000)
    ess = res.effective_sample_size
    post = ess[eq:]
    print(f"GAS x={density} N={N} dt={dt:.0e}: E/N={res.energy_mean:.6g} "
          f"+/- {res.energy_stderr:.3g} | ess post-eq: min={post.min():.0f} "
          f"mean={post.mean():.0f} median={np.median(post):.0f} (of {walkers})",
          flush=True)


if __name__ == "__main__":
    run(256, 64, 1e-5)
    run(256, 144, 1e-5)
    run(400, 64, 1e-5)
