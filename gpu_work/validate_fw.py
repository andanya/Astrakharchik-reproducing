"""Validate forward-walking pure-g2 branching DMC."""
import numpy as np
from dipoles2d.config import system_from_config
from dipoles2d.trial import make_trial
from dipoles2d.dmc import DMCSettings
from dipoles2d.dmc_gpu_fw import run_dmc_fw

DT = {'gas': 1.0e-5, 'solid': 6e-6}

def run(phase, x, size):
    cfg = {'phase': phase, 'density': float(x), 'trial': {'match_distance_fraction': 0.25}}
    if phase == 'gas': cfg['n_particles'] = size
    else: cfg['lattice_shape'] = size; cfg['trial']['alpha'] = None
    box, lat, N = system_from_config(cfg)
    alpha = 6.0/lat.spacing**2 if phase == 'solid' else 0.0
    sites = lat.sites if lat is not None else None
    trial = make_trial(phase=phase, box=box, match_distance_fraction=0.25, alpha=alpha, sites=sites)
    r = run_dmc_fw(trial, density=x, phase=phase, n_particles=N,
                   settings=DMCSettings(walkers=512, steps=8000, equilibration=2500, block_size=200,
                                        time_step=DT[phase], seed=7, max_log_weight=35.0),
                   sites=sites, fw_steps=60)
    t1 = 2*np.pi*x**1.5/np.sqrt(N)
    print(f'{phase:5s} x={x} N={N}: E/N={r.energy_mean:.1f}+/-{r.energy_stderr:.2f} '
          f'pop[min/mean/max]={r.population.min()}/{int(r.population.mean())}/{r.population.max()}')
    print(f'      pure-g2 tail={r.g2_tail_per_particle:.1f}  g2=1 ref={t1:.1f}  ratio={r.g2_tail_per_particle/t1:.3f}')
    return r

if __name__ == '__main__':
    print('=== forward-walking pure-g2 DMC ===')
    run('gas', 290.0, 64)
    run('solid', 290.0, [10, 12])
    print('PASS if: pop bounded; energies sensible; gas ratio ~1; solid ratio near 1 (pure g2)')
