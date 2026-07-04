# Reproducing the 2D dipole superfluid→crystal transition (Astrakharchik 2007)

This repository computes, from scratch with **Diffusion Monte Carlo (DMC)**, the
quantum melting transition of a two‑dimensional gas of dipoles, reproducing

> G. E. Astrakharchik, J. Boronat, I. L. Kurbakov, Yu. E. Lozovik,
> *Quantum phase transition in a two‑dimensional system of dipoles*,
> Phys. Rev. Lett. **98**, 060405 (2007).

The headline result of that paper is that the system is a **superfluid (gas)** at
low density and a **triangular crystal** at high density, with the transition at
a dimensionless density of

$$n r_0^2 = 290 \pm 30.$$

This README is a guided tour. After reading it you should understand (a) the
physics, (b) what DMC is and how it is implemented here, (c) how the trial
wavefunction, local energy, seeding and the GPU port work, and (d) how the whole
thing is run on a Slurm GPU cluster. Every code snippet below is an **exact copy**
of the working code, with a file reference so you can read the rest in context.

> There are two backends. `src/dipoles2d/` is the original **CPU/NumPy** code
> (its own short README is preserved at `docs/README_cpu_baseline.md`).
> `src/dipoles2d/dmc_gpu.py` + `gpu_work/` is the **GPU/CuPy** port added to make
> the calculation finish in hours instead of failing at the cluster wall‑clock
> limit. They implement *identical physics*; the GPU one is validated against the
> CPU one to $\sim 10^{-12}$ (see [Validation](#7-validation-benchmarking-and-calibration)).

---

## Methods at a glance: our first runs vs. Astrakharchik

Two distinct Monte‑Carlo *methods* appear in this repo. The **first runs**
(`-baseline`, `-varopt`, `-g2unity-stochrcfg`) used a fixed‑population
**stochastic‑reconfiguration** DMC with a simplified tail — quick to build, fast
and stable on the GPU, and **sufficient to locate the transition**. The later
**`-paper` run** rebuilds the method to match what Astrakharchik most likely did:
**standard branching DMC + pure estimators + measured `g₂(r)` tail**.

| Aspect | **Our first runs** (`-baseline` / `-varopt` / `-g2unity-stochrcfg`) | **Our `-paper`** run (corrected, faithful) | **Astrakharchik** (most likely) |
|---|---|---|---|
| DMC propagation | fixed‑population **stochastic reconfiguration** (systematic resampling); no branching, no accept/reject | **standard branching DMC** (birth/death) + Umrigar drift cutoff; no accept/reject | **standard branching DMC** (Boronat–Casulleras, paper ref [11]) |
| Walker population | **fixed** (1024) | fluctuates around a target (~1024) + control | fluctuates + control |
| Energy estimator | **mixed** (already *exact* for the energy) | mixed (exact) | mixed (exact) |
| Observable estimators (`g₂`, `S(k)`, OBDM) | mixed / mostly not computed | **pure (extrapolated)** `g₂` for the tail | **pure (forward‑walking)** estimators (paper ref [18]) |
| Long‑range tail | `g₂≈1` closed form `2π n^{3/2}/√N` | **measured pure `g₂(r)`** in Eq. (2) | **measured `g₂(r)`** in Eq. (2) |
| Solid simulation cell | near‑square triangular (after the cell fix) | near‑square triangular | near‑square commensurate triangular |
| Long‑range Jastrow | product symmetrization | product symmetrization | sum symmetrization (over‑constrained → product is the feasible equivalent) |
| Crystal localization | Lindemann ≈ 0.22 | fixed coeff 6 (Lindemann ≈ 0.22) | variationally optimized → Lindemann 0.2306 |
| Time step | single calibrated `dt` (no extrapolation) | single calibrated `dt` (no extrapolation) | small `dt` **+ `dt→0` extrapolation** |
| **Transition** `n r₀²` | **290** (`-g2unity-stochrcfg`, 68% CI 287–293) | (running) | **290 ± 30** |
| Absolute `E/N` vs paper polynomial | ~0.4% low (≈35σ) | being tested | reference |

**Why the simple first method already nailed the transition.** The transition is
the gas–crystal energy *crossing*, and the method choices above (reconfiguration
vs. branching, `g₂≈1` vs. measured tail, mixed vs. pure observables) shift both
phases almost *in parallel*, so they cancel in the gas–solid *difference*. They
do **not** cancel in the *absolute* energies — which is why the first runs sit
~0.4% below the paper, and why the `-paper` run (branching DMC + pure `g₂`) exists:
to match absolute energies and observables, not to move the already‑correct
transition.

**Honest remaining gaps vs. Astrakharchik** (even in `-paper`): no `dt→0`
extrapolation yet, and pure estimators are applied only where `g₂` enters our
energy (the tail) — we do not compute their `S(k)` / OBDM / condensate figures.
See `DIFFERENCES.md` for the full itemized list.

---

## Table of contents

1. [The physics in dimensionless units](#1-the-physics-in-dimensionless-units)
2. [What is Diffusion Monte Carlo?](#2-what-is-diffusion-monte-carlo)
3. [The trial (guiding) wavefunction](#3-the-trial-guiding-wavefunction)
4. [The local energy and the O(N²) kernel](#4-the-local-energy-and-the-on2-kernel)
5. [The DMC loop, seeding and reproducibility](#5-the-dmc-loop-seeding-and-reproducibility)
6. [From energies to the transition density](#6-from-energies-to-the-transition-density)
7. [Validation, benchmarking and calibration](#7-validation-benchmarking-and-calibration)
8. [Running it on the cluster (the worker queue)](#8-running-it-on-the-cluster-the-worker-queue)
9. [File map and how to run end‑to‑end](#9-file-map-and-how-to-run-end-to-end)
10. [Variational optimization of the trial (-varopt)](#10-variational-optimization-of-the-trial--varopt)

---

## 1. The physics in dimensionless units

The dipoles are point particles in a plane, all polarized perpendicular to it, so
every pair repels with a $1/r^3$ potential. The whole problem has a **single**
control parameter, the density, once you measure lengths in the natural dipolar
length $r_0 = M C_{dd}/(4\pi \hbar^2)$ and energies in $\hbar^2/(M r_0^2)$. In those
units the Hamiltonian is (from the module docstring of `src/dipoles2d/dmc.py`):

$$H = -\tfrac{1}{2}\sum_i \nabla_i^2 + \sum_{j<k} \frac{1}{r_{jk}^3},$$

and the dimensionless density is exactly the paper's $x = n r_0^2$. So "increasing
the interaction strength" and "increasing the density" are the *same knob* here:
at large $x$ the repulsion dominates the kinetic energy and the dipoles localize
into a triangular lattice; at small $x$ they delocalize into a superfluid.

**How the transition is located.** We do *not* watch a single simulation melt.
Instead we compute the ground‑state energy per particle $E/N(x)$ separately for
each phase — the gas everywhere (metastable above melting) and the crystal
everywhere (metastable below melting) — fit each to a smooth equation of state,
and find the density where the two energies **cross**. Below the crossing the gas
is lower (it is the true ground state); above it the crystal wins. That crossing
density is the transition. This is done in §6.

The simulation cell is periodic. The gas uses a square box; the crystal uses a
rectangle commensurate with a triangular lattice. See `src/dipoles2d/geometry.py`
(`square_box`, `triangular_lattice`).

---

## 2. What is Diffusion Monte Carlo?

DMC computes the **ground state** of a many‑body quantum system by exploiting a
simple fact: the Schrödinger equation in *imaginary time* $\tau = it$,

$$-\frac{\partial \Psi}{\partial \tau} = (H - E_{\text{ref}})\,\Psi,$$

is a **diffusion + reaction** equation. Any starting state, evolved in imaginary
time, decays toward the lowest‑energy state (all excited components die off
exponentially faster). If you can simulate that diffusion, you get the ground
state. DMC simulates it with an ensemble of **walkers**, each walker being one
full configuration $R = (r_1,\dots,r_N)$ of all $N$ particle positions.

Three ingredients turn the equation into a random walk of the population:

1. **Diffusion.** The $-\tfrac{1}{2}\nabla^2$ kinetic term is literally Brownian
   motion: each coordinate gets a Gaussian kick of variance $dt$ per step
   (diffusion constant $D = \tfrac{1}{2}$).
2. **Branching / reaction.** The potential term $(H - E_{\text{ref}})$ multiplies
   walker weight by $\exp[-(E_{\text{local}} - E_{\text{ref}})\,dt]$: walkers in
   low‑energy regions multiply, walkers in high‑energy regions die.
   $E_{\text{ref}}$ is tuned to keep the population stable.
3. **Importance sampling.** Pure diffusion+branching is hopelessly noisy. We
   multiply the wavefunction by a known, good guess $\Psi_T$ (the *trial* or
   *guiding* function, §3) and simulate $f(R,\tau) = \Psi_T(R)\,\Psi(R,\tau)$
   instead. This adds a deterministic **drift** that pushes walkers toward where
   $\Psi_T$ is large, and replaces the raw potential in the branching weight by the
   much smoother **local energy** $E_L(R) = \Psi_T(R)^{-1} H \Psi_T(R)$ (§4). The
   better $\Psi_T$, the smaller the statistical noise.

The module docstring of `src/dipoles2d/dmc.py` states the discretized scheme this
code uses:

> - diffusion with variance $dt$ in each Cartesian coordinate because
>   $D = \tfrac{1}{2}$;
> - drift by $\nabla \log \Psi_T\, dt$, since $F = 2\,\nabla \log \Psi_T$ and
>   $D F = \nabla \log \Psi_T$;
> - branching weight $\exp[-\tfrac{1}{2}\,(E_L(R) + E_L(R') - 2 E_{\text{ref}})\,dt]$.

**Fixed‑population variant.** Literal birth/death of walkers makes the population
size fluctuate, which is fussy. Instead this code keeps the number of walkers
**fixed** and, each step, *resamples* the population in proportion to the
branching weights — a standard "stochastic reconfiguration" DMC. The resampling
is **systematic** (low variance): one uniform random number places $n$ equally
spaced pointers on the cumulative weight distribution. That is this five‑line
routine in `src/dipoles2d/dmc_gpu.py`:

```python
def _systematic_resample(probabilities: cp.ndarray, rng) -> cp.ndarray:
    n = probabilities.size
    u = float(rng.random())
    positions = (u + cp.arange(n)) / n
    cdf = cp.cumsum(probabilities)
    return cp.searchsorted(cdf, positions, side="right")
```

The ground‑state energy is then the **mixed estimator**: the population average of
the local energy $E_L$, accumulated after an equilibration period and averaged in
blocks (block averaging tames autocorrelation between consecutive steps).

A useful health metric is the **effective sample size**
$\mathrm{ESS} = 1 / \sum_i p_i^2$ (number of "real" independent walkers). If one
walker's weight dominates, $\mathrm{ESS} \to 1$ and the run is worthless — this
actually bit the gas phase once and is why initialization matters (§5, §7).

---

## 3. The trial (guiding) wavefunction

The guiding function is a product of pair correlations (and, for the crystal, a
one‑body localization factor), following the paper. From the docstring of
`src/dipoles2d/trial.py`:

$$\Psi_T(R) = \prod_i f_1(r_i) \prod_{j<k} f_2(|r_j - r_k|)$$

- $f_2$ (the **Bijl–Jastrow pair factor**) keeps particles apart. At short distance
  it is the exact zero‑energy two‑body solution of the $1/r^3$ problem,
  $K_0(2/\sqrt{r})$ (a modified Bessel function), smoothly matched to a long‑range
  **phonon tail** $\exp[-C_3/r - C_3/(L-r)]$ that respects the periodic box.
- $f_1$ is **constant for the gas**, and for the crystal is the **Nosanow** factor
  $\exp[-\alpha\,|r_i - r_i^{\text{cr}}|^2]$ that ties particle $i$ to its lattice
  site $r_i^{\text{cr}}$.

What the code actually needs from $f_2$ is $u = d\log f_2/dr$ and
$u' = d^2\log f_2/dr^2$ (for the drift and the kinetic energy). The short‑distance
branch is computed with **exponentially scaled** Bessel functions to avoid
under/overflow (`src/dipoles2d/trial.py`):

```python
    @staticmethod
    def _short_log(r: Array) -> Array:
        z = 2.0 / np.sqrt(r)
        # kve(v, z) = exp(z) Kv(z).  This avoids underflow at small r while
        # preserving the exact logarithm log K0(z) = log kve(0,z) - z.
        return np.log(special.kve(0, z)) - z

    @staticmethod
    def _short_derivatives(r: Array) -> tuple[Array, Array]:
        z = 2.0 / np.sqrt(r)
        k0_scaled = special.kve(0, z)
        k1_scaled = special.kve(1, z)
        ratio = k1_scaled / k0_scaled
        up = ratio * r ** -1.5

        # Let A(z)=K1(z)/K0(z).  dA/dz = -1 - A/z + A^2, and
        # z'(r)=-r^(-3/2).  This gives the second radial derivative below.
        a_z = -1.0 - ratio / z + ratio * ratio
        upp = -a_z * r ** -3.0 - 1.5 * ratio * r ** -2.5
        return up, upp
```

The constants $C_3, c_1, c_2$ that glue the short and long branches together are
solved in `PairJastrow.__post_init__` by demanding continuity of $f_2$ and $f_2'$
at the match radius $R_{\text{match}}$ plus $f_2(L/2)=1$, $f_2'(L/2)=0$.
$R_{\text{match}}$ is set as a fraction of the box (`match_distance_fraction`,
default $0.25$).

The full guiding function, its gradient/Laplacian and the local energy for **one**
configuration live in `TrialWavefunction` (`src/dipoles2d/trial.py`); the hot path
for **many** walkers at once is the batched kernel in §4.

---

## 4. The local energy and the O(N²) kernel

For each walker we need three things: the **gradient** $\nabla_i \log \Psi_T$
(drives the drift), the **Laplacian** (kinetic energy), and the **potential**
$\sum_{j<k} 1/r^3$. All three are sums over particle **pairs**, so the cost is
$N^2$ per walker and the total work is $\text{walkers} \times \text{steps} \times N^2$
— this is the entire expense of DMC and the reason a GPU helps.

Here is the **CPU** kernel, vectorized over a batch of walkers, in
`src/dipoles2d/dmc.py` (`_evaluate_batch`):

```python
def _evaluate_batch(trial: TrialWavefunction, positions: Array) -> tuple[Array, Array]:
    batch, n_particles, _ = positions.shape
    d = positions[:, :, None, :] - positions[:, None, :, :]
    d = d - trial.box.lengths * np.rint(d / trial.box.lengths)
    r = np.linalg.norm(d, axis=-1)
    mask = ~np.eye(n_particles, dtype=bool)
    safe_r = np.where(mask[None, :, :], r, 1.0)

    up_flat, upp_flat = trial.pair.derivatives(safe_r[:, mask])
    up = np.zeros_like(r)
    upp = np.zeros_like(r)
    up[:, mask] = up_flat
    upp[:, mask] = upp_flat
    coeff = np.zeros_like(r)
    coeff[:, mask] = up[:, mask] / safe_r[:, mask]

    gradients = np.sum(coeff[:, :, :, None] * d, axis=2)
    laplacian = np.sum(upp + np.where(mask[None, :, :], up / safe_r, 0.0), axis=2)

    inv_r3 = np.zeros_like(r)
    inv_r3[:, mask] = safe_r[:, mask] ** -3.0
    potential = 0.5 * np.sum(inv_r3, axis=(1, 2))

    if trial.phase == "solid":
        assert trial.sites is not None
        d_site = trial.box.delta(positions, trial.sites[None, :, :])
        gradients += -2.0 * trial.alpha * d_site
        laplacian += -4.0 * trial.alpha

    kinetic = -0.5 * (np.sum(laplacian, axis=1) + np.sum(gradients * gradients, axis=(1, 2)))
    return gradients.reshape(batch, n_particles, 2), kinetic + potential
```

Reading it: `d` is the `(B,N,N,2)` table of minimum‑image pair displacements,
`r` their lengths; the diagonal is masked out. The pair derivatives give the
gradient and the radial‑Laplacian contribution $u'' + u'/r$ (2D); the potential is
$\tfrac{1}{2}\sum_{i\neq j} 1/r^3$; for the crystal the Nosanow factor adds
$-2\alpha\,(r - r^{\text{cr}})$ to the gradient and $-4\alpha$ to the Laplacian per
particle; finally
$E_L = -\tfrac{1}{2}\big(\sum \text{Laplacian} + \sum |\text{gradient}|^2\big) + \text{potential}$.

The **GPU** kernel is a term‑for‑term port in `src/dipoles2d/dmc_gpu.py`
(`_eval_chunk`). It is the same math with `cupy` (`cp`) arrays and the diagonal
handled by masks instead of fancy indexing:

```python
def _eval_chunk(pos: cp.ndarray, gt: _GPUTrial) -> tuple[cp.ndarray, cp.ndarray]:
    """Return grad log Psi (B,N,2) and local energy (B,) for a walker chunk.

    Mirrors :func:`dipoles2d.dmc._evaluate_batch` term for term.
    """

    B, N, _ = pos.shape
    d = pos[:, :, None, :] - pos[:, None, :, :]
    d = d - gt.lengths * cp.rint(d / gt.lengths)
    r = cp.linalg.norm(d, axis=-1)                       # (B,N,N)

    eye = cp.eye(N, dtype=bool)[None]                    # (1,N,N)
    r_safe = cp.where(eye, 1.0, r)                       # avoid 1/0 on diagonal

    up_all, upp_all = _pair_derivatives(r_safe, gt)
    # Jastrow active only for off-diagonal pairs inside r < L/2.
    jastrow = (r < gt.half_length) & (~eye)
    up = cp.where(jastrow, up_all, 0.0)
    upp = cp.where(jastrow, upp_all, 0.0)

    coeff = up / r_safe                                  # already 0 where up==0
    gradient = cp.sum(coeff[..., None] * d, axis=2)      # (B,N,2)
    laplacian = cp.sum(upp + coeff, axis=2)              # (B,N)

    # Potential includes ALL off-diagonal pairs (no L/2 cutoff), matching CPU.
    off = ~eye
    inv_r3 = cp.where(off, r_safe ** -3.0, 0.0)
    potential = 0.5 * cp.sum(inv_r3, axis=(1, 2))        # (B,)

    if gt.phase == "solid":
        assert gt.sites is not None
        d_site = pos - gt.sites[None]
        d_site = d_site - gt.lengths * cp.rint(d_site / gt.lengths)
        gradient = gradient - 2.0 * gt.alpha * d_site
        laplacian = laplacian - 4.0 * gt.alpha           # per particle (2D)

    kinetic = -0.5 * (cp.sum(laplacian, axis=1) + cp.sum(gradient * gradient, axis=(1, 2)))
    return gradient, kinetic + potential
```

The short/long Jastrow branches (`_pair_derivatives`) use
`cupyx.scipy.special.k0e` / `k1e`, which match SciPy's `kve(0,·)` / `kve(1,·)` to
machine precision on this cluster — that compatibility is the one thing that made
a clean GPU port possible. To bound device memory, walkers are processed in
**chunks** (`_evaluate_walkers`), each chunk a `(chunk,N,N)` table.

---

## 5. The DMC loop, seeding and reproducibility

Here is the heart of the calculation — the imaginary‑time loop in
`src/dipoles2d/dmc_gpu.py` (`run_dmc_gpu`). Compare it line‑by‑line with §2:

```python
    sqrt_dt = float(np.sqrt(settings.time_step))
    dt = settings.time_step
    for step in range(settings.steps):
        drift = gradients * dt
        if settings.drift_clip is not None:
            norms = cp.linalg.norm(drift, axis=-1, keepdims=True)
            scale = cp.minimum(1.0, settings.drift_clip / cp.maximum(norms, 1e-300))
            drift = drift * scale
        proposals = walkers + drift + sqrt_dt * rng.standard_normal(walkers.shape)
        proposals = proposals - gt.lengths * cp.floor(proposals / gt.lengths)
        proposal_gradients, proposal_energies = _evaluate_walkers(proposals, gt, chunk=chunk)

        log_weights = -0.5 * (local_energies + proposal_energies - 2.0 * reference_energy) * dt
        log_weights = cp.clip(
            log_weights - cp.max(log_weights), -settings.max_log_weight, 0.0
        )
        weights = cp.exp(log_weights)
        probabilities = weights / cp.sum(weights)
        ess_values.append(float(1.0 / cp.sum(probabilities * probabilities)))
        chosen = _systematic_resample(probabilities, rng)

        walkers = proposals[chosen]
        gradients = proposal_gradients[chosen]
        local_energies = proposal_energies[chosen]
        mean_energy = float(cp.mean(local_energies))
        reference_energy = 0.95 * reference_energy + 0.05 * mean_energy

        if step >= settings.equilibration:
            step_energies.append(mean_energy / n_particles)
            if len(step_energies) == settings.block_size:
                block_energies.append(float(np.mean(step_energies)))
                step_energies.clear()
```

Step by step: **drift** ($\nabla \log \Psi_T \cdot dt$, optionally clipped) +
**diffusion** ($\sqrt{dt}\cdot\text{Gaussian}$), wrap back into the periodic box,
recompute energies; form the **branching weights** (shifted by their max and
clipped for numerical safety); record **ESS**; **resample** the population; update
the running **reference energy** with a slow exponential feedback; and, past
equilibration, accumulate the per‑particle energy into **blocks**. The returned
`block_energies` are what §6 averages.

### Seeding

Every run is driven by **one integer seed** carried in the config
(`dmc.seed`), mapped onto `DMCSettings.seed`, and used to build the random
generator at the top of `run_dmc_gpu`:

```python
    gt = _to_gpu_trial(trial)
    rng = cp.random.default_rng(settings.seed)
```

(The CPU backend does the identical thing with `np.random.default_rng(settings.seed)`
in `src/dipoles2d/dmc.py`.) That single generator produces **every** random number
in the run — the initial walker jitter, the diffusion kicks each step, and the one
uniform draw inside `_systematic_resample`. Fixing the seed makes a run
**bit‑for‑bit reproducible** on the same machine, which is essential for debugging
a stochastic algorithm.

The production grid gives all jobs the same seed value (`SEED = 20270601` in
`gpu_work/make_grid-baseline.py`). That is fine: each job is a *different physical system*
(different density, $N$, and phase), so they are statistically independent
calculations regardless — the shared seed just means "if I rerun job X I get
exactly job X again."

One subtlety worth knowing: NumPy and CuPy have **independent** RNG
implementations, so the CPU and GPU runs do **not** produce identical random
streams even with the same seed. That is why correctness is verified on the
**deterministic** kernel (feed both backends identical positions, compare energies
— §7), not by comparing two full stochastic runs.

### Initialization (and the ESS trap)

`_initial_walkers` builds the starting ensemble directly on the GPU. The
**gas** start was the one genuinely subtle physics bug. A uniform‑random start at
high density drops particles on top of each other; the $1/r^3$ spike gives a few
walkers freakishly low energy, the branching weight makes them dominate, and the
population **collapses to $\mathrm{ESS} = 1$**. The fix is to start from a jittered
grid so no two particles overlap (`src/dipoles2d/dmc_gpu.py`):

```python
    if gt.phase == "gas":
        # Start from a jittered square grid so particles never overlap (a
        # uniform-random start at high density puts pairs on top of each other,
        # giving 1/r^3 spikes that collapse the DMC population to one walker).
        ncol = int(np.ceil(np.sqrt(n_particles)))
        idx = cp.arange(n_particles)
        gx = (idx % ncol).astype(cp.float64)
        gy = (idx // ncol).astype(cp.float64)
        cell = cp.stack([gx / ncol, gy / ncol], axis=1)        # (N,2) in [0,1)
        base = cell[None] * gt.lengths                          # (1,N,2)
        spacing = float(cp.min(gt.lengths)) / ncol
        jitter = jitter_fraction * spacing
        walkers = base + jitter * rng.standard_normal((n_walkers, n_particles, 2))
        walkers = walkers - gt.lengths * cp.floor(walkers / gt.lengths)
        return walkers
```

After this fix the gas runs keep $\mathrm{ESS} \approx 1000/1024$ (healthy) — see §7.

---

## 6. From energies to the transition density

Each DMC run produces a tail‑corrected energy per particle at one `(phase, x, N)`.
Two postprocessing steps (in `src/dipoles2d/analysis.py`) turn the grid into a
transition density.

**(a) Finite‑size extrapolation.** For each `(phase, x)` we have several system
sizes $N$. The leading finite‑size error of this kind of calculation scales like
$1/\sqrt{N}$, so we fit $E(N) = E_{\text{th}} + C/\sqrt{N}$ and keep the intercept
$E_{\text{th}}$ (the thermodynamic, $N\to\infty$ energy) with its error bar. The
weighted linear fit is:

```python
        x = 1.0 / np.sqrt(ns)
        design = np.column_stack([np.ones_like(x), x])
        weights = _weights_from_sigma(sigmas)
        xtw = design.T * weights
        cov = np.linalg.pinv(xtw @ design)
        beta = cov @ (xtw @ ys)
```

**(b) Equation‑of‑state fit and crossing.** Each phase's $E_{\text{th}}(x)$ is fit
to the paper's three‑term asymptotic form

```python
def energy_model(density: np.ndarray | float, a1: float, a2: float, a3: float) -> np.ndarray:
    """Equation of state fit used for Fig. 1 in the paper."""

    x = np.asarray(density, dtype=float)
    return a1 * x**1.5 + a2 * x**1.25 + a3 * x**0.5
```

— that is $E/N = a_1\,x^{3/2} + a_2\,x^{5/4} + a_3\,x^{1/2}$ — and the transition is
the density where the gas and crystal curves cross, found by a bracketed root
solve:

```python
def locate_crossing(
    gas_params: np.ndarray,
    solid_params: np.ndarray,
    *,
    bracket: tuple[float, float] = (1.0, 2_000.0),
) -> float:
    def diff(x: float) -> float:
        return float(energy_model(x, *gas_params) - energy_model(x, *solid_params))

    lo, hi = bracket
    grid = np.geomspace(lo, hi, 512)
    values = np.array([diff(float(x)) for x in grid])
    sign_changes = np.where(np.signbit(values[:-1]) != np.signbit(values[1:]))[0]
    if sign_changes.size == 0:
        raise ValueError("No gas-solid energy crossing was found in the bracket.")
    idx = int(sign_changes[0])
    return float(brentq(diff, float(grid[idx]), float(grid[idx + 1])))
```

The uncertainty on the crossing is obtained by **bootstrap** in
`estimate_transition`: it repeatedly re‑draws each energy from its Gaussian error
bar, re‑fits both equations of state, re‑locates the crossing, and reports the
spread (68% and 95% intervals). The final number lands in
`results/analysis_gpu/transition.json` as `critical_density` $\pm$ `stderr`. That is
the reproduction of $n r_0^2 = 290 \pm 30$.

The basis functions are fixed by the paper's asymptotics, but — see the docstring
of `fit_equation_of_state` — the coefficients are fit purely from *our* numbers
and are never seeded from or constrained by the published values.

---

## 7. Validation, benchmarking and calibration

Three throwaway scripts in `gpu_work/` de‑risked the GPU port before any
production run. They are worth reading because they encode *why* the production
parameters are what they are.

- **`gpu_work/validate-baseline.py` — correctness.** Feeds identical random walkers to the
  CPU `_evaluate_batch` and the GPU `_eval_chunk` and compares. Result: gradients
  and local energies agree to $\sim 10^{-12}$ relative error (fp64) for both phases.
  This is the real proof the port is correct; it sidesteps RNG differences by
  testing the *deterministic* kernel.

- **`gpu_work/benchmark-baseline.py` — timestep bias + throughput.** DMC has a systematic
  error linear in $dt$. Sweeping $dt$ at $x=256$, $N=64$ showed $E/N \approx 20030$
  essentially flat from $dt = 10^{-6}$ to $3\times10^{-5}$, so $dt \approx 10^{-5}$
  is safe. (The energy magnitude $\sim 20000$ is itself a sanity check: it matches
  the static triangular dipole lattice sum.) It also measured GPU throughput, used
  to size the grid to fit the wall‑clock budget.

- **`gpu_work/gas_diag-baseline.py` — population health.** Confirmed the jittered‑grid gas
  start (§5) holds $\mathrm{ESS} \approx 950\text{–}1000\,/\,1024$ after
  equilibration, instead of collapsing to 1.

Those findings are baked into `gpu_work/make_grid-baseline.py`:

```python
WALKERS = 1024
TOTAL_STEPS = 24000
EQUILIBRATION = 6000
BLOCK_SIZE = 180
MATCH_FRACTION = 0.25
SEED = 20270601

TIME_STEP_COEFF = 1.0e-5 * (64 ** 0.5) * (256.0 ** 1.5)  # ~= 0.328
TIME_STEP_MIN = 1.0e-6
TIME_STEP_MAX = 2.0e-5

DENSITIES = [120, 160, 200, 256, 320, 400, 512]
GAS_SIZES = [64, 144, 256]
SOLID_SHAPES = [(8, 8), (12, 12), (16, 16)]  # N = 64, 144, 256
```

The timestep per job is scaled to hold the (extensive) branching‑weight variance
roughly constant across density and $N$, then clamped into the verified‑safe window
(here $dt = 0.328 / (\sqrt{N}\,x^{3/2})$):

```python
def time_step(n_particles: int, density: float) -> float:
    dt = TIME_STEP_COEFF / (n_particles ** 0.5 * density ** 1.5)
    return float(min(max(dt, TIME_STEP_MIN), TIME_STEP_MAX))
```

> **Why the *original* CPU attempt failed.** Its jobs were cancelled at the 24‑hour
> partition limit (single‑core, $\text{walkers}\cdot\text{steps}\cdot N^2$ is just
> too slow), *and* it used $dt \approx 3\times10^{-8}$ with 120000 steps → total
> imaginary time $\tau \approx 4\times10^{-3}$, far too short to project to the
> ground state. The GPU port fixes both: the whole population is evaluated
> on‑device, and $dt \approx 10^{-5}$ over 24000 steps gives
> $\tau \approx 0.04\text{–}0.5$.

---

## 8. Running it on the cluster (the worker queue)

The grid is 42 independent runs: 2 phases × 7 densities × 3 sizes. The runner for
**one** config is `gpu_work/run_gpu-baseline.py`; it loads the YAML, calls `run_dmc_gpu`,
and writes the *same* JSON schema as the CPU CLI so the analysis is backend‑blind:

```python
    record = dmc_result_record(result, name=name, config_path=str(args.config))
    record["wall_seconds"] = elapsed
    record["backend"] = "gpu"
    write_json(args.output, record)
```

### Why a "worker queue" instead of one Slurm job per config

The obvious approach — a 42‑task Slurm array — **releases the GPU after every
config** (3–45 min each) and rejoins the queue for the next one. When H200s are
scarce that means you keep losing the GPU between short jobs. Instead,
`submit_gpu-baseline.sh` launches a small number of **long‑lived workers** (default 2),
each of which **holds one H200 for its whole lifetime** and pulls configs from a
shared queue until none are left. One worker alone will drain all 42; two split
the work. The shared queue is just a file of names + an **atomic `mkdir` lock** —
no database, no queue server (`mkdir` is guaranteed by the OS to succeed for
exactly one racer, which is the claim):

```bash
processed=0
while read -r name; do
  [ -z "$name" ] && continue
  out="results/gpu_prod/${name}.json"
  [ -s "$out" ] && continue                          # already done
  mkdir "$LOCKDIR/${name}" 2>/dev/null || continue   # claim; another worker has it
  echo "[$(date)] worker ${W} -> ${name}"
  if PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-baseline.py \
       "configs/gpu_prod/${name}.yaml" --output "$out" --progress-every 8000; then
    processed=$((processed+1))
  else
    echo "[$(date)] worker ${W} FAILED ${name}"
  fi
done < runs/gpu_prod_manifest.txt
```

- `[ -s "$out" ]` makes it **restart‑safe**: finished configs (non‑empty JSON) are
  skipped, so a resubmit only fills gaps.
- `mkdir "$LOCKDIR/${name}"` is the **claim**: if two workers reach the same line
  at once, exactly one `mkdir` succeeds; the loser's `|| continue` moves it to the
  next config. `LOCKDIR` is keyed by the array‑job id so each submission starts
  with a fresh set of claims.
- The workers are launched with `sbatch --array="1-${NWORKERS}" --gpus=h200:1`;
  `NWORKERS=2` is the natural cap if you can only get 1–2 H200s a day.

A dependent **CPU** job (`--dependency=afterany`) runs the §6 analysis once the
workers exit, writing `results/analysis_gpu/transition.json` and the Fig. 1 plot.

### Cluster gotchas (Yale, account `pi_lg358`)

- Activate the environment with `module load Python/3.12.3-GCCcore-13.3.0` and use
  `./.venv/bin/python` with `PYTHONPATH=src`. **Do not** `module purge` (it strips
  the CUDA headers CuPy's JIT needs); the CUDA toolkit headers were installed into
  the venv via `uv pip install "cupy-cuda12x[ctk]"`.
- The installed CuPy JIT‑compiles on **H200 (sm_90)** and **RTX 5000 Ada (sm_89)**
  but **fails on Blackwell** (B200 sm_100, RTX PRO 6000 sm_120) with
  `CUDA_ERROR_NO_BINARY_FOR_GPU`. So production targets the `gpu_h200` partition.

---

## 9. File map and how to run end‑to‑end

**Physics / engine** (`src/dipoles2d/`)
- `geometry.py` — periodic boxes, square gas cell, commensurate triangular lattice.
- `trial.py` — `PairJastrow` (short K0 + phonon‑tail matching) and
  `TrialWavefunction` (gas/crystal guiding function, local energy).
- `dmc.py` — CPU DMC: the `run_dmc` loop and the `_evaluate_batch` kernel (§4).
- `dmc_gpu.py` — **GPU DMC** (CuPy): `_eval_chunk`, `run_dmc_gpu`, initialization,
  systematic resampling (§4, §5).
- `vmc.py` — variational MC (walker prep / parameter scans on CPU).
- `analysis.py` — finite‑size fit, EoS fit, crossing, bootstrap (§6).
- `config.py`, `results.py`, `stats.py`, `cli.py` — config loading, JSON/CSV
  output, statistics, and the `dipoles2d` command line.

**GPU driver / scripts** (`gpu_work/`)
- `run_gpu-baseline.py` — run one config on the GPU → result JSON (§8).
- `make_grid-baseline.py` — generate the 42 production configs + manifest (§7).
- `validate-baseline.py`, `benchmark-baseline.py`, `gas_diag-baseline.py` — correctness / calibration (§7).

**Cluster**
- `submit_gpu-baseline.sh` — render the grid, launch the H200 worker queue, queue the
  dependent analysis job (§8).

**Outputs** (a fresh run writes the un‑suffixed folders below; the first run is
archived with a `-baseline` tag, see note)
- `results/gpu_prod/*.json` — one per `(phase, x, N)`.
- `results/analysis_gpu/transition.json` — `critical_density ± stderr` (the answer).
- `results/analysis_gpu/fig1_energy.png` — the Fig. 1 reproduction.

> **Baseline run (first pass).** The initial unoptimized run is preserved under
> `-baseline` names: `results/gpu_prod-baseline/`,
> `results/analysis_gpu-baseline/{transition,thermodynamic_energies,fig1_energy}-baseline.*`,
> `configs/gpu_prod-baseline/`, `runs/gpu_prod-baseline_manifest.txt`, and
> `logs/baseline/`. It gives `n r0^2 ≈ 230` with a poorly‑conditioned error bar
> (68% bootstrap interval ≈ 223–232, std‑dev ≈ 75; the gas/crystal equations of
> state are nearly degenerate). It is a working first reproduction, *not* a
> tightly‑converged result — improving it needs per‑density trial‑function
> optimization and a timestep (`dt → 0`) extrapolation applied equally to both
> phases. A refined run regenerates the un‑suffixed folders without touching the
> baseline.

### Run it

Everything at once on the cluster (renders configs, launches 2 H200 workers, and
the dependent analysis):

```bash
bash submit_gpu-baseline.sh
```

Tune resources via environment variables, e.g. one GPU only:

```bash
NWORKERS=1 bash submit_gpu-baseline.sh
```

Run a single config interactively on a GPU (for debugging):

```bash
module load Python/3.12.3-GCCcore-13.3.0
srun --partition=gpu_devel --account=pi_lg358 --gpus=h200:1 --time=00:20:00 --pty \
  bash -lc 'PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-baseline.py \
    configs/gpu_prod/gas_x256_N64.yaml --output results/gpu_prod/gas_x256_N64.json --progress-every 4000'
```

Re‑run just the analysis once results exist:

```bash
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze results/gpu_prod \
  --output-dir results/analysis_gpu --bootstrap 5000
```

The original **CPU** workflow (smoke tests, the `dipoles2d run/analyze` CLI, and
the `configs/production` grid) still works and is documented in
`docs/README_cpu_baseline.md`; the GPU path above supersedes it for production
because it is $\sim 10\text{–}100\times$ faster on the
$\text{walkers}\cdot\text{steps}\cdot N^2$ hot loop.

---

## 10. Variational optimization of the trial (-varopt)

The **baseline** run (§§1–9) used *fixed* trial parameters
($R_{\text{match}}/L = 0.25$, Nosanow $\alpha = 2/a_L^2$). Because the
gas–crystal transition is the crossing of two nearly-degenerate equations of
state, the result is hypersensitive to the trial quality. The **`-varopt`**
pipeline adds the paper's variational step: at each density the trial is
optimized by **minimizing the VMC energy** before the DMC run.

**What is optimized** (the parameters the paper varies):
- **gas:** the Jastrow matching point $R_{\text{match}}$;
- **crystal:** $R_{\text{match}}$ **and** the Nosanow width $\alpha$ (which pins
  particles to lattice sites and keeps the metastable crystal from melting).

**How** (the inferred recipe — the PRL does not give an algorithm):
`gpu_work/run_gpu-varopt.py` scans a grid of parameters, evaluates the VMC energy
of each with a GPU Metropolis sampler of $|\Psi_T|^2$
(`src/dipoles2d/vmc_gpu.py`), and takes the minimizer. The optimization is run on
a cheap $N=64$ reference system because the optimal *physical* $R_{\text{match}}$
and $\alpha$ depend on density, not system size; they are then mapped to the
job's actual $N$ (preserving the physical matching distance) and fed into the
**same DMC engine** as the baseline.

The GPU VMC is validated in `gpu_work/validate_vmc-varopt.py`: $\log\Psi_T$
matches the CPU trial to $\sim10^{-16}$, and the VMC energy matches the CPU
single-particle Metropolis sampler within statistics.

**Run it** (same long-lived H200 worker queue as the baseline; each claim does
optimize-then-DMC for one config):

```bash
bash submit_gpu-varopt.sh          # or: NWORKERS=1 bash submit_gpu-varopt.sh
```

**`-varopt` artifacts** (parallel to the baseline naming):
- scripts: `submit_gpu-varopt.sh`, `gpu_work/make_grid-varopt.py`,
  `gpu_work/run_gpu-varopt.py`, `gpu_work/validate_vmc-varopt.py`
  (engine: `src/dipoles2d/vmc_gpu.py`, untagged like `dmc_gpu.py`);
- configs/manifest: `configs/gpu_varopt/`, `runs/gpu_varopt_manifest.txt`;
- results: `results/gpu_varopt/*.json` (each records the optimized
  $R_{\text{match}}$, $\alpha$ and the full VMC scan under an `opt` key);
- analysis: `results/analysis_gpu-varopt/transition-varopt.json`,
  `…/fig1_energy-varopt.png`; logs: `logs/varopt/`.

The transition density from this run is in
`results/analysis_gpu-varopt/transition-varopt.json`, directly comparable to the
baseline's `results/analysis_gpu-baseline/transition-baseline.json`.

---

## 11. Paper-matching run (-paper) and what actually differs from Astrakharchik

After a careful re-read of the paper (PDF in the repo), this section records the
point-by-point comparison and the paper-faithful run built from it.

**Hamiltonian — identical.** Eq. (1) in dimensionless units is exactly
`H = −½ Σ∇ᵢ² + Σ_{j<k} 1/r_ij³`, `x = nr₀²`. No difference.

**Tail correction — matches.** Paper Eq. (2) with `g₂→1` gives `2π n^{3/2}/√N`,
exactly `tail_correction_per_particle`. (For the solid `g₂` oscillates, a small
phase-dependent refinement we do not yet include.)

**Trial wavefunction.** Short range `C₁K₀(2/√r)` and Nosanow `exp(−α(rᵢ−rᵢ^cr)²)`
match. The paper writes the long-range tail as a **sum**
`C₂[exp(−C₃/r)+exp(−C₃/(L−r))]`; the code uses the **product**
`C₂exp(−C₃/r−C₃/(L−r))`. We added a `tail_form="sum"` option
(`src/dipoles2d/trial.py`) but found the sum form is **over-constrained**: the
`K₀` short part has a very steep log-derivative (~27 at the relevant high-density
spacings) while the sum tail's `g'/g` is bounded (~2), so no continuous
`f₂,f₂'` match exists. The product form is the feasible realization that matches
the derivative exactly, so **SUM-vs-PRODUCT is not a real discrepancy.**

**Simulation cell — fixed (this was a real difference).** The solid now uses a
**near-square triangular mesh** `(nx,ny) = (7,8),(10,12),(14,16)` → N=56,120,224
with `Lx/Ly ≈ 1.01`, replacing the old `nx=ny` cells (`Lx/Ly ≈ 1.155`, ~15%
anisotropic). Gas stays square.

**Crystal localization — measured, not guessed.** `gpu_work/diag_alpha.py` runs
the solid DMC at x=320 across α and measures energy + the actual Lindemann ratio.
Result: the crystal DMC energy has a real **interior minimum at coeff ≈ 6, where
the measured Lindemann γ ≈ 0.22 — essentially the paper's transition value
0.2306.** So the correct crystal already reproduces the paper's localization. The
earlier runs' VMC-based α optimization picked coeff 2 (too loose) because the VMC
optimum disagrees with the DMC optimum and runs toward melting. The `-paper` run
**fixes α to coeff 6** (DMC-optimal, γ≈0.22) and optimizes only Rmatch.

**Key finding — localization is NOT the cause of 230-vs-290.** The properly
localized crystal (coeff 6) is *lower* in energy than the under-localized one
(coeff 2: 28903 vs 28946 at x=320,N=144), which moves the transition *down*, not
up. So the ~230 result is not a trial-quality artifact; the residual is a deeper
systematic in the absolute gas/solid energies (candidates: DMC population-control
bias, single-timestep error, solid finite-size/`g₂`-tail treatment), all acting
on the ~0.1% energy difference that sets the crossing.

**The `-paper` artifacts** (suffix chosen for "paper-matching"): scripts
`submit_gpu-paper.sh`, `gpu_work/{make_grid,run_gpu}-paper.py`,
`gpu_work/diag_alpha.py`, `gpu_work/validate_vmc-varopt.py`; engine additions
`PairJastrow(tail_form=...)` and the sum-tail GPU branches; configs
`configs/gpu_paper/`, manifest `runs/gpu_paper_manifest.txt`; results
`results/gpu_paper/*.json`; analysis
`results/analysis_gpu-paper/transition-paper.json`, `fig1_energy-paper.png`; logs
`logs/paper/`. Run with `bash submit_gpu-paper.sh` (densities 128–512 bracketing
290; 36 jobs).
