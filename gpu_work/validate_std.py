"""Validate the fixed standard branching DMC + pure(extrapolated)-g2 tail."""
import numpy as np
from dipoles2d.config import system_from_config
from dipoles2d.trial import make_trial
from dipoles2d.dmc import DMCSettings
from dipoles2d.dmc_gpu import run_dmc_gpu
from dipoles2d.dmc_gpu_std import run_dmc_std

DT = {'gas': 1.0e-5, 'solid': 5.2e-6}

def setup(phase, density, size):
    cfg = {'phase': phase, 'density': float(density), 'trial': {'match_distance_fraction': 0.25}}
    if phase == 'gas': cfg['n_particles'] = size
    else: cfg['lattice_shape'] = size; cfg['trial']['alpha'] = None
    box, lat, N = system_from_config(cfg)
    alpha = 6.0 / lat.spacing**2 if phase == 'solid' else 0.0
    sites = lat.sites if lat is not None else None
    return make_trial(phase=phase, box=box, match_distance_fraction=0.25, alpha=alpha,
                      sites=sites), N

def g2unity(density, N):
    return 2*np.pi*density**1.5/np.sqrt(N)

def run(phase, density, size):
    trial, N = setup(phase, density, size)
    s = DMCSettings(walkers=512, steps=6000, equilibration=2000, block_size=200,
                    time_step=DT[phase], seed=7, max_log_weight=35.0)
    r = run_dmc_std(trial, density=density, phase=phase, n_particles=N, settings=s,
                    sites=getattr(trial,'sites',None),
                    vmc_g2_kwargs={'sweeps':800,'burn_in':300})
    t1 = g2unity(density, N)
    print(f'{phase:5s} x={density} N={N}: E/N={r.energy_mean:.1f}+/-{r.energy_stderr:.2f} '
          f'pop[min/mean/max]={r.population.min()}/{int(r.population.mean())}/{r.population.max()}')
    print(f'      tail: pure-g2={r.g2_tail_per_particle:.1f}  g2=1 ref={t1:.1f}  ratio={r.g2_tail_per_particle/t1:.3f}')
    return r

if __name__ == '__main__':
    print('=== fixed standard branching DMC + pure-g2 tail ===')
    g = run('gas', 320.0, 64)
    run('solid', 320.0, [10, 12])
    print()
    print('=== cross-check gas: std branching DMC vs SR DMC (same trial) ===')
    trial, N = setup('gas', 320.0, 64)
    sr = run_dmc_gpu(trial, density=320.0, phase='gas', n_particles=N,
                     settings=DMCSettings(walkers=512, steps=6000, equilibration=2000,
                                          block_size=200, time_step=1e-5, seed=7, max_log_weight=35.0))
    d = abs(g.energy_mean - sr.energy_mean); c = np.hypot(g.energy_stderr, sr.energy_stderr)
    print(f'  std={g.energy_mean:.1f}+/-{g.energy_stderr:.2f}  SR={sr.energy_mean:.1f}+/-{sr.energy_stderr:.2f}  '
          f'|diff|={d:.1f} ({d/c:.1f} sigma)')
    print('PASS if: pop bounded ~[0.5,2]x512; gas pure-g2 ratio ~1; energies agree within ~3 sigma')
