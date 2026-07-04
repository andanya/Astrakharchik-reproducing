"""Validate the CuPy batched Ewald + the Ewald DMC."""
import numpy as np, cupy as cp
from dipoles2d.geometry import triangular_lattice, square_box
from dipoles2d.trial import make_trial
from dipoles2d.config import system_from_config
from dipoles2d.dmc import DMCSettings
from dipoles2d.ewald import ewald_energy_np
from dipoles2d.dmc_gpu import _to_gpu_trial
from dipoles2d.dmc_gpu_ewald import make_ewald_params, _ewald_potential, run_dmc_ewald

print('=== (1) CuPy batched Ewald vs NumPy on the perfect triangular lattice ===')
for x,(nx,ny) in [(256.0,(8,8)),(290.0,(10,12)),(384.0,(14,16))]:
    lat=triangular_lattice(nx,ny,x); s=lat.sites; L=lat.box.lengths; N=s.shape[0]
    trial=make_trial(phase='solid',box=lat.box,match_distance_fraction=0.25,alpha=6.0/lat.spacing**2,sites=s)
    gt=_to_gpu_trial(trial)
    ew=make_ewald_params(L,N,eta_scale=6.0,g_shells=8)
    U_gpu=float(_ewald_potential(cp.asarray(s[None]),gt,ew)[0])
    U_np=ewald_energy_np(s,L,eta=ew.eta,r_shells=0,g_shells=8)
    print(f'  x={x} N={N}: gpu/N/x^1.5={U_gpu/N/x**1.5:.4f}  np={U_np/N/x**1.5:.4f}  (exact 4.446)  rel-diff={abs(U_gpu-U_np)/abs(U_np):.1e}')

print('=== (2) short Ewald DMC (no tail) ===')
def run(phase,x,size,dt):
    cfg={'phase':phase,'density':float(x),'trial':{'match_distance_fraction':0.25}}
    if phase=='gas': cfg['n_particles']=size
    else: cfg['lattice_shape']=size; cfg['trial']['alpha']=None
    box,lat,N=system_from_config(cfg)
    alpha=6.0/lat.spacing**2 if phase=='solid' else 0.0
    sites=lat.sites if lat is not None else None
    trial=make_trial(phase=phase,box=box,match_distance_fraction=0.25,alpha=alpha,sites=sites)
    r=run_dmc_ewald(trial,density=x,phase=phase,n_particles=N,
                    settings=DMCSettings(walkers=512,steps=5000,equilibration=1500,block_size=200,time_step=dt,seed=7,max_log_weight=35.0),
                    sites=sites)
    print(f'  {phase:5s} x={x} N={N}: E/N(Ewald, NO tail)={r.energy_mean:.1f}+/-{r.energy_stderr:.2f} '
          f'ess_min={r.effective_sample_size.min():.0f}  classical 4.446 x^1.5={4.446*x**1.5:.0f}')
run('gas',290.0,64,1e-5)
run('solid',290.0,[10,12],6e-6)
print('PASS if: gpu==np (rel<1e-3); ess healthy; solid E/N > classical (zero-point adds)')
