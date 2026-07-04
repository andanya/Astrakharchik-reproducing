# Differences between this implementation and Astrakharchik et al. (PRL 98, 060405, 2007)

Status legend: ✅ matches · ≈ differs but equivalent · ⚠️ real difference (affects
absolute energy ~0.4%, not the transition) · 🔧 being addressed in the new `-paper` run.

## Physics / setup
- ✅ **Hamiltonian & units:** `H = −½Σ∇² + Σ_{j<k} 1/r³`, lengths in `r₀`, energies in
  `ℏ²/Mr₀²`, control parameter `x = nr₀²`. Perpendicular dipoles → isotropic repulsion.
- ✅ **Statistics:** bosons; nodeless positive guiding function.
- ✅ **Simulation cell:** square gas; near-square commensurate triangular solid
  (after the cell fix). The old `nx=ny` anisotropic cell is kept as the
  `-paper-distorted` control run.
- ✅ **Finite-size law** `E(N) = E_th + C/√N`.
- ≈ **Transition locator:** we use the gas–solid energy crossing; the paper uses the
  Maxwell double-tangent. They coincide because the coexistence region is negligible
  (stated in the paper).

## Trial wavefunction
- ✅ **Short-range Jastrow** `C₁K₀(2/√r)`.
- ✅ **Crystal one-body factor:** Nosanow `exp(−α(rᵢ−rᵢ^cr)²)`, **non-symmetrized**
  (no permanent) — same as the paper. (Bose exchange negligible for a localized crystal.)
- ≈ **Long-range Jastrow:** paper writes a **sum** `C₂[e^{−C₃/r}+e^{−C₃/(L−r)}]`; we use
  the **product** `C₂e^{−C₃/r−C₃/(L−r)}`. The sum form is over-constrained (no continuous
  `f₂,f₂′` match for the steep `K₀` part), so the product is the feasible, equivalent
  realization.
- ≈ **Crystal α:** we fix coeff≈6 (the DMC-energy optimum, measured Lindemann ≈0.22 =
  the paper's 0.2306); the paper variationally optimizes it. Same result, different route.
- ✅ **Rmatch:** variationally optimized (both phases).

## Potential summation scheme (found 2026-07-01, tested by `-resolve`)
- ⚠️ **Cut at L/2 vs all min-image pairs:** Eq. (2)'s tail integrates from `L/2`,
  which implies the paper's potential sum is **truncated at r < L/2**; our code sums
  **all** min-image pairs (corner pairs with `L/2 < r < L/√2` included) *and* adds the
  same tail → corner pairs double-counted (+~1.5% of E at N=56, measured 437/particle
  at solid x=256; decays ~1/√N so E_th is unaffected, but per-N energies are NOT
  comparable to the paper's inset without matching the scheme). The `-resolve` run
  adds a `potential_cutoff: half_box` pipeline reproducing their scheme exactly.
- ⚠️ **Finite-size extrapolation reach:** the paper's Fig. 1 inset (digitized:
  `gpu_work/paper_inset_x256_solid.csv`) uses N up to ~1000; we stopped at N≤400 and
  our Ewald E(N) increments violate the 1/√N form inside our N range → our E_th are
  suspected under-extrapolated by ~0.2–0.4% (≈ the whole offset). `-resolve` runs
  gas N=900 / solid N=1020.

## Tail correction (long-range `1/r³`)
- ✅ **`g₂` in the tail:** Eq. (2) is `½n∫_{L/2}^∞ V(r) g₂(r) 2πr dr`. The
  `-g2unity-stochrcfg` run used the `g₂≈1` limit (`2π n^{3/2}/√N`); the **new `-paper`
  run uses the PURE (extrapolated) `g₂(r) = 2 g₂_mixed(DMC) − g₂_VMC`** (validated: gas
  tail ratio 0.99, solid 1.02 — the real crystal-structure correction).
- ≈ **Real-space + tail vs Ewald:** both we and the paper use real-space interactions +
  an analytical tail from `L/2` (neither uses Ewald).
- ✅ **Pure estimators:** added (extrapolated estimator) for the `g₂` tail. Note: for the
  *energy* the DMC mixed estimator is already exact, so pure estimators only matter for
  observables (g₂/S(k)/OBDM); we apply it where g₂ enters (the tail). S(k)/OBDM/condensate
  are still not computed (out of scope).

## DMC algorithm
- ✅ **Propagation:** `-g2unity-stochrcfg` used fixed-population **stochastic
  reconfiguration**. The **new `-paper` run uses standard branching DMC
  (Boronat–Casulleras, the paper's ref [11]): drift–diffusion + birth/death branching +
  population control + Umrigar drift cutoff, NO Metropolis accept/reject** (B–C does not
  use one). Validated: standard-DMC energy agrees with SR to 0.4σ; population stable.
  _(A first attempt that added a Metropolis accept/reject gave 4% acceptance and a
  population blow-up — removed, since B–C is accept/reject-free.)_
- ⚠️ **Population-control bias:** still finite walkers (~1024 target); a candidate for the
  residual ~0.4% absolute-energy offset. The branching run will show whether it changes.
- ⚠️ **Time-step:** single calibrated `dt`, **no `dt→0` extrapolation yet** (deferred by
  request).

## What the new -paper / -paper-distorted runs change (vs -g2unity-stochrcfg)
- standard branching DMC instead of stochastic reconfiguration;
- pure (extrapolated) `g₂(r)` tail instead of `g₂≈1`;
- `-paper` keeps near-square cells; `-paper-distorted` uses the anisotropic nx=ny cells
  to re-measure the cell-shape effect with the corrected method.
- Validated backend; running now (results/gpu_paper, results/gpu_paper-distorted).

## Parameters / sizes
- **N (this work):** gas 64,144,256 (square); solid 56,120,224 (near-square triangular).
  Different N per phase is unavoidable (square vs commensurate triangular) and harmless
  (each extrapolated to N→∞). The PRL does not tabulate its N.
- **Densities (this work):** 128,196,256,320,384,512 (brackets 290). Paper: 11 points,
  32–1024.
- **Walkers:** 1024 target. **Steps:** 24000, equilibration 6000. Paper values unstated.

## Scope (computed by the paper, not here)
- Condensate fraction, static structure factor S(k), Feynman excitation/roton spectrum.
  We compute only the energy/transition (+ Lindemann via a diagnostic).

## Result so far
- Transition reproduced: **n r₀² ≈ 290** (`-g2unity-stochrcfg`, 68% CI 287–293) vs the
  paper's 290 ± 30. Absolute energies ~0.4% (≈35σ) below the paper's polynomial — a
  parallel offset that cancels in the transition; targeted by the new `-paper` run.

---
_(This file will be updated with what the new `-paper` / `-paper-distorted` runs change.)_
