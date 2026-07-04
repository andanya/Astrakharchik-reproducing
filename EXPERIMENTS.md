# Experiments log — Astrakharchik 2D-dipole transition (n r0² = 290 ± 30)

Target: reproduce the gas→triangular-crystal quantum melting density. Each entry:
what was done, conclusion vs the paper, health. Concise by design.

## Pre-existing in the folder (before this work)
- **CPU DMC code (Codex-generated):** `src/dipoles2d/` NumPy/SciPy DMC — trial
  (Bijl-Jastrow + Nosanow), importance-sampled fixed-population DMC, finite-size
  + EoS analysis, CLI, configs, tests. Physics framework correct; CPU-only.
- **Failed CPU production attempt:** single-core array jobs over densities 32–1024.
  Cancelled at the 24 h partition limit AND under-projected (dt≈3e-8, τ≈4e-3). No
  usable result. Health: broken (wall-time + projection).

## GPU reproduction work (this project)
1. **GPU env probe.** CuPy + `cupyx.scipy.special.k0e/k1e` match SciPy to 1e-16.
   Works on H200 (sm_90) / RTX-5000-Ada (sm_89); fails on Blackwell. Health: good.
2. **GPU DMC backend** (`dmc_gpu.py`), on-device port of the O(N²) kernel.
   Validated vs CPU local energies to **~1e-12**. Conclusion: faithful, ~10–100×
   faster. Health: good.
3. **Timestep + throughput benchmark.** E/N flat for dt = 1e-6…3e-5 → dt≈1e-5
   has negligible bias; energy magnitude matches the triangular lattice sum.
   Health: good (dt calibrated).
4. **Gas ess fix.** Uniform-random init collapsed the gas population (ess→1);
   switched to jittered-lattice init → ess≈1000/1024. Health: good.
5. **Baseline run** (`-baseline`, 42 jobs, fixed trial). In-range crossing
   **n r0² ≈ 230** (68% CI 226–234). Conclusion: right ballpark, ~20% low.
   Health: ok but uncertainty ill-conditioned (near-degenerate EoS).
6. **Variational-optimization run** (`-varopt`). Minimized VMC energy over Rmatch
   (gas) and Rmatch+α (solid). Crossing **≈ 232** — unchanged. The optimizer drove
   α to the loose floor (Lindemann 0.5). Note: the auto-reported 3.54 is a spurious
   out-of-range crossing artifact. Conclusion: trial optimization did not move it.
7. **Careful paper re-read.** Hamiltonian and tail correction (2π n^{3/2}/√N) match
   exactly. The paper's long-range "sum" Jastrow is over-constrained (no continuous
   f₂,f₂′ match for the steep K₀ part) → the code's product form is the feasible,
   equivalent realization. Found two real differences: cell anisotropy and α choice.
8. **α diagnostic** (`diag_alpha.py`, x=320, anisotropic cell). Crystal DMC energy
   minimizes at coeff≈6 where measured Lindemann γ≈0.22 ≈ paper's 0.2306. Showed the
   correct crystal already matches the paper's localization; α was not the cause.
9. **GPU VMC sampler + optimizer** (`vmc_gpu.py`). Whole-config Metropolis of
   |Ψ_T|²; log Ψ matches CPU to 1e-16 and VMC energy matches CPU within stats.
   Health: good (used for Rmatch optimization).
10. **Paper-matching run** (`-paper`, 36 jobs, running). Near-square triangular
    cells (7,8),(10,12),(14,16) [Lx/Ly≈1.01 vs old 1.155]; crystal fixed at the
    DMC-optimal coeff 6 (γ≈0.22); Rmatch optimized; product tail. **Preliminary
    crossing ≈ 292 (34/36 jobs)** — matches the paper's 290 ± 30. Conclusion: the
    **simulation-cell anisotropy was the dominant culprit**; the proper near-square
    triangular mesh + correct localization recovers the transition. Health: good
    (final number + error bar pending the last 2 jobs and bootstrap).

11. **Energy-offset diagnosis (2026-07-01).** Why do all our E_th sit ~0.3–0.45%
    below the paper's polynomial? Established: (a) the offset in scaled units is
    ~constant 0.019·x^{3/2} (Ewald run vs paper fit); (b) Ewald vs min-image+tail
    agree, so interaction handling per se is not it; (c) digitized the paper's
    Fig. 1 from the arXiv vector EPS (`gpu_work/paper_inset_x256_solid.csv`):
    their DATA sit on their FIT (no fit artifact), and the INSET shows their
    finite-size study used **N up to ~1000** with E(N) approaching E_th from
    BELOW, while our tail-corrected E(N) approaches from ABOVE. Root causes
    identified: (i) Eq. (2)'s tail-from-L/2 implies their potential is
    **truncated at r < L/2**, ours sums all min-image pairs (corner pairs
    double-counted vs the tail, +~1.5% at N=56, decays ~1/√N — validated on GPU:
    corner E/N = 437 at solid x=256 N=56); (ii) our own Ewald E(N) increments
    (+15,+14 gas x=200) violate the fitted 1/√N form (ratio 1.1 vs 2.0 expected)
    → our E_th from N≤400 likely under-extrapolated by ~0.2–0.4%. CAVEAT: a
    smoke test of the paper-scheme (cut) code at solid x=256 N=56 gave ~22813
    vs their digitized 22974±13 — if that persists at production quality, a
    per-N gap remains beyond scheme+extrapolation (then dt/walker ladders and
    exact anchors decide whose absolute energies carry the bias).
12. **`-resolve` run (submitted; SLURM array 16938538, analysis 16938539).**
    One combined run: (A1) paper-scheme cut+tail solid x=256 at THEIR inset
    sizes N=30..1020 → point-by-point overlay; (A3) cut gas sizes; (B) dt
    ×{0.5,2} and walker {2048,4096} ladders (Ewald x=256); (A2) Ewald large-N
    (gas 400/900, solid 460/1020) → near-extrapolation-free E_th; (C) Ewald EoS
    on the paper's density grid 32–1024 (merged with the finished -ewald
    200–400) → like-for-like (a1,a2,a3) comparison. Independent anchors:
    classical Madelung 4.4462·x^{3/2} (verified) + exact harmonic ZPE
    4.2449·x^{5/4} (computed; paper fit sits +11–12% of ZPE above harmonic at
    x≥512 — plausible anharmonicity, consistent floor). Smoke-validated
    (validate_cut: GPU vs NumPy 1e-14). Health: pending queue.

13. **`-resolve` complete (2026-07-04, 98 configs incl. appended repairs/dt-scan).**
    Verdict on the ~0.4% deficit: **dominated by under-extrapolation**. At x=256
    the finite-size increments decay anomalously slowly (near-transition), and
    E(N) keeps rising to N~1000: Ewald solid E(56..1020) = 22848, 22902, 22941,
    22989, 23029; extrapolating the last pair gives E_th ≈ 23125±15 (cut arm
    agrees) vs the paper's 23106.5 — **consistent**. Per-N cut-scheme gap vs
    their digitized inset shrinks −148 (N=56) → −90 (288) → −43 (1020): the two
    datasets converge at large N; the residual small-N offset points at their
    small-N points being mildly high (tail model / finite dt). Ladders (Ewald,
    x=256): SR dt bias linear, −44 at solid N=224 (dt→0 = 22985±3), gas flat;
    population bias ≈ +20 at 1024 walkers, ~N-independent (N=224 vs 504) — net
    corrections ≈ ±0.1%, mostly canceling. Branching dt-scan (paper's algorithm,
    cut scheme): E(dt) *decreases* with dt (clipping + discontinuous cut-V
    variance dominate); the all-pairs branching run showed the positive wing
    (+26..30 at dt≈5e-6) — so a positive finite-dt bias in the 2007 data stays
    plausible but unprovable with our implementation. High-x anchor: our solid
    E_th(1024) ≈ harmonic floor + 6.6% of ZPE (γ²≈4% plausible) vs paper fit
    +11% — favors ours at the fit edge. Merged-EoS crossing 301.6±1.6 (stat);
    N-coverage is inhomogeneous, honest range ~290–305, within the paper's
    290±30. Bottom line: **no real energy discrepancy — E_th agrees within
    joint (mostly extrapolation-form) errors; earlier deficit was finite-size
    reach + scheme/per-N comparisons.**

## Ideas suggested but not yet implemented
- **Walker-count + dt→0 convergence study** (`-converge`): test/remove DMC
  population-control bias and time-step error on the ~0.1% gas-solid difference.
- **Solid g₂-tail correction:** use the actual oscillatory g₂(r) in Eq. (2) for the
  crystal instead of the g₂≈1 asymptote (small phase-dependent refinement).
- **Wider density grid (paper's 32–1024)** to pin the global EoS asymptotics.
- **Pure estimators** for structure factor / OBDM (Fig. 2–4) — paper computes these;
  we only did the energy/transition.
- **Symmetrized (permanent) crystal trial** — almost certainly negligible (see note
  in chat); listed for completeness.

## Bottom line vs Astrakharchik
Hamiltonian, units, tail correction, Jastrow (product realization), and crystal
ansatz (non-symmetrized Nosanow) all match. With the paper-faithful near-square
triangular cell and correct crystal localization, the transition reproduces
**~292 vs the paper's 290 ± 30** (preliminary). Earlier ~230 was a simulation-cell
(mesh) artifact, not a physics error.
