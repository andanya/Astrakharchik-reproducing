"""Energy postprocessing and transition localization."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import sqrt
from typing import Iterable

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class ThermodynamicEnergy:
    phase: str
    density: float
    energy: float
    stderr: float
    slope: float
    n_points: int


@dataclass(frozen=True)
class TransitionEstimate:
    critical_density: float
    stderr: float
    ci68: tuple[float, float]
    ci95: tuple[float, float]
    gas_params: np.ndarray
    solid_params: np.ndarray
    bootstrap_samples: np.ndarray


def energy_model(density: np.ndarray | float, a1: float, a2: float, a3: float) -> np.ndarray:
    """Equation-of-state fit used for Fig. 1 in the paper."""

    x = np.asarray(density, dtype=float)
    return a1 * x**1.5 + a2 * x**1.25 + a3 * x**0.5


def scaled_fig1_energy(density: np.ndarray | float, energy: np.ndarray | float) -> np.ndarray:
    """Fig. 1 plots E/N divided by (n r0^2)^(3/2)."""

    x = np.asarray(density, dtype=float)
    return np.asarray(energy, dtype=float) / x**1.5


def finite_size_extrapolate(records: Iterable[dict]) -> list[ThermodynamicEnergy]:
    """Fit E(N)=E_th+C/sqrt(N) after adding the dipolar tail correction."""

    grouped: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for record in records:
        grouped[(str(record["phase"]), float(record["density"]))].append(record)

    rows: list[ThermodynamicEnergy] = []
    for (phase, density), items in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        ns = np.array([float(item["n_particles"]) for item in items])
        ys = np.array([float(item["energy_tail_corrected"]) for item in items])
        sigmas = np.array([float(item.get("energy_stderr", np.nan)) for item in items])
        if len(items) == 1:
            rows.append(
                ThermodynamicEnergy(
                    phase=phase,
                    density=density,
                    energy=float(ys[0]),
                    stderr=float(sigmas[0]) if np.isfinite(sigmas[0]) else float("nan"),
                    slope=float("nan"),
                    n_points=1,
                )
            )
            continue

        x = 1.0 / np.sqrt(ns)
        design = np.column_stack([np.ones_like(x), x])
        weights = _weights_from_sigma(sigmas)
        xtw = design.T * weights
        cov = np.linalg.pinv(xtw @ design)
        beta = cov @ (xtw @ ys)
        residuals = ys - design @ beta
        dof = max(1, len(ys) - 2)
        if np.all(weights == 1.0):
            cov *= float(np.sum(residuals * residuals) / dof)
        rows.append(
            ThermodynamicEnergy(
                phase=phase,
                density=density,
                energy=float(beta[0]),
                stderr=float(sqrt(max(cov[0, 0], 0.0))),
                slope=float(beta[1]),
                n_points=len(items),
            )
        )
    return rows


def fit_equation_of_state(rows: Iterable[ThermodynamicEnergy], phase: str) -> tuple[np.ndarray, np.ndarray]:
    """Fit the three-coefficient EOS using only supplied numerical data.

    The basis functions are fixed by the paper's asymptotic argument, but the
    coefficients are not seeded from, constrained by, or compared with the
    published numerical fit.  Since the model is linear in the coefficients,
    weighted least squares is sufficient and avoids any hidden prior.
    """

    selected = [row for row in rows if row.phase == phase]
    if len(selected) < 3:
        raise ValueError(f"Need at least three densities to fit the {phase} equation of state.")
    x = np.array([row.density for row in selected], dtype=float)
    y = np.array([row.energy for row in selected], dtype=float)
    sigma = np.array([row.stderr for row in selected], dtype=float)
    valid = np.isfinite(sigma) & (sigma > 0.0)
    if np.any(valid):
        sigma = np.where(valid, sigma, np.nanmedian(sigma[valid]))
    else:
        sigma = None
    design = np.column_stack([x**1.5, x**1.25, x**0.5])
    if sigma is None:
        weights = np.ones_like(y)
    else:
        weights = 1.0 / sigma**2
    xtw = design.T * weights
    cov = np.linalg.pinv(xtw @ design)
    params = cov @ (xtw @ y)
    if sigma is None:
        residuals = y - design @ params
        dof = max(1, len(y) - design.shape[1])
        cov *= float(np.sum(residuals * residuals) / dof)
    return params, cov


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


def estimate_transition(
    rows: Iterable[ThermodynamicEnergy],
    *,
    n_bootstrap: int = 1_000,
    seed: int = 97531,
) -> TransitionEstimate:
    rows = list(rows)
    gas_params, _ = fit_equation_of_state(rows, "gas")
    solid_params, _ = fit_equation_of_state(rows, "solid")
    central = locate_crossing(gas_params, solid_params)

    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_bootstrap):
        sampled = []
        for row in rows:
            sigma = row.stderr if np.isfinite(row.stderr) and row.stderr > 0.0 else 0.0
            sampled.append(
                ThermodynamicEnergy(
                    phase=row.phase,
                    density=row.density,
                    energy=float(rng.normal(row.energy, sigma)),
                    stderr=row.stderr,
                    slope=row.slope,
                    n_points=row.n_points,
                )
            )
        try:
            gp, _ = fit_equation_of_state(sampled, "gas")
            sp, _ = fit_equation_of_state(sampled, "solid")
            boot.append(locate_crossing(gp, sp))
        except (RuntimeError, ValueError, FloatingPointError):
            continue

    samples = np.asarray(boot, dtype=float)
    if samples.size < max(20, n_bootstrap // 20):
        stderr = float("nan")
        ci68 = (float("nan"), float("nan"))
        ci95 = (float("nan"), float("nan"))
    else:
        stderr = float(np.std(samples, ddof=1))
        ci68 = tuple(float(v) for v in np.quantile(samples, [0.16, 0.84]))
        ci95 = tuple(float(v) for v in np.quantile(samples, [0.025, 0.975]))

    return TransitionEstimate(
        critical_density=central,
        stderr=stderr,
        ci68=ci68,
        ci95=ci95,
        gas_params=gas_params,
        solid_params=solid_params,
        bootstrap_samples=samples,
    )


def _weights_from_sigma(sigmas: np.ndarray) -> np.ndarray:
    valid = np.isfinite(sigmas) & (sigmas > 0.0)
    if not np.any(valid):
        return np.ones_like(sigmas, dtype=float)
    filled = np.where(valid, sigmas, np.nanmedian(sigmas[valid]))
    return 1.0 / filled**2
