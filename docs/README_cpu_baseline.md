# Astrakharchik 2D dipoles reproduction

This repository implements a CPU baseline for the diffusion Monte Carlo (DMC)
workflow used in G. E. Astrakharchik, J. Boronat, I. L. Kurbakov, and
Yu. E. Lozovik, *Quantum phase transition in a two-dimensional system of
dipoles*, Phys. Rev. Lett. 98, 060405 (2007).

The code uses the paper's dimensionless units:

- length: `r0 = M Cdd / (4 pi hbar^2)`;
- energy: `hbar^2 / (M r0^2)`;
- density variable: `x = n r0^2`;
- Hamiltonian: `H = -1/2 sum_i laplacian_i + sum_{i<j} 1 / r_ij^3`.

## What is implemented

- Importance-sampled fixed-population DMC with drift, diffusion, and branching.
- Gas guiding function with the paper's Bijl-Jastrow pair factor.
- Crystal guiding function with the same pair factor plus a Nosanow Gaussian on
  a commensurate triangular lattice.
- Short-distance `K0(2/sqrt(r))` pair factor matched to the phonon tail
  `exp[-C3/r - C3/(L-r)]`, with `f2(L/2)=1` and `f2'(L/2)=0`.
- Dipolar tail correction and thermodynamic extrapolation
  `E(N) = E_th + C / sqrt(N)`.
- Equation-of-state fit
  `E/N = a1 x^(3/2) + a2 x^(5/4) + a3 x^(1/2)` and bootstrap localization of
  the gas-crystal crossing.
- One-body density matrix estimator for Fig. 4 using
  `g1_extrapolated = 2 g1_mixed - g1_VMC`.

## Quick check

```bash
uv run pytest
uv run dipoles2d run configs/quick/gas_smoke.yaml --output results/quick/gas.json
uv run dipoles2d run configs/quick/solid_smoke.yaml --output results/quick/solid.json
```

The quick configs are only smoke tests. They are too small to reproduce the
paper.

## Real Fig. 1 energy workflow

Render the production grid into one YAML per job and one command file:

```bash
uv run python scripts/render_config_grid.py \
  configs/production/fig1_energy_grid.yaml \
  --output-dir configs/generated/fig1 \
  --results-dir results/fig1 \
  --commands-output runs/fig1_commands.sh
```

Run the jobs. On a workstation, use a modest parallelism such as 4-8 jobs; on a
cluster, submit each line as an array job.

```bash
xargs -P 4 -I {} sh -c "{}" < runs/fig1_commands.sh
```

Postprocess the finite-size energies, locate the transition, and plot Fig. 1:

```bash
uv run dipoles2d analyze results/fig1 \
  --output-dir results/analysis_fig1 \
  --bootstrap 5000

uv run python scripts/plot_fig1.py results/fig1 \
  --output results/analysis_fig1/fig1_energy.png \
  --with-fit
```

The transition estimate is written to
`results/analysis_fig1/transition.json`.

## Fig. 4 condensate workflow

```bash
uv run python scripts/render_config_grid.py \
  configs/production/fig4_obdm_grid.yaml \
  --output-dir configs/generated/fig4 \
  --results-dir results/fig4 \
  --commands-output runs/fig4_commands.sh

xargs -P 4 -I {} sh -c "{}" < runs/fig4_commands.sh

uv run python scripts/postprocess_fig4.py results/fig4/*.summary.json \
  --csv-output results/analysis_fig4/fig4_condensate.csv \
  --plot-output results/analysis_fig4/fig4_condensate.png
```

## Variational parameter scans

The paper minimizes `Rmatch` in the gas and both `Rmatch` and `alpha` in the
solid. The production grid uses conservative defaults, but serious runs should
scan around them:

```bash
uv run dipoles2d optimize \
  configs/production/solid_variational_scan_x256_N144.yaml \
  --output results/optimization/solid_x256_N144.csv
```

Copy the best `match_distance_fraction` and `alpha` into the generated YAML for
that density/size before launching the long DMC job. Repeat at representative
densities and sizes.

## CPU or GPU?

The original algorithm is a CPU-friendly quantum Monte Carlo calculation. This
implementation is NumPy/SciPy CPU code with batched pair evaluations. It should
be run on CPUs first; renting GPUs will not help unless the pair kernels are
ported to a GPU array backend. The expensive part is `walkers * steps * N^2`,
and the production grid is embarrassingly parallel across density, phase, and
system size. For a transition-quality error bar, expect a multi-core
workstation or CPU cluster job, not a laptop run.
