"""Trial wave functions and local energies.

The implementation follows the guiding functions described in Astrakharchik
et al., PRL 98, 060405 (2007):

    Psi_T(R) = prod_i f1(r_i) prod_{j<k} f2(|r_j-r_k|)

For the gas, f1 is constant.  For the crystal, f1 is the Nosanow localization
factor exp[-alpha |r_i-r_i^cr|^2] on a triangular lattice.  The pair factor is
the zero-energy two-body solution K0(2/sqrt(r)) at short distance, matched to a
phonon tail exp[-C3/r - C3/(L-r)] whose derivative vanishes at L/2.  The
matching constants are solved from continuity of f2 and f2' at Rmatch plus
f2(L/2)=1.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy import special

from .geometry import Array, Box, pairwise_minimum_images


def _asarray_1d(r: Array | float) -> Array:
    return np.asarray(r, dtype=float)


@dataclass(frozen=True)
class PairJastrow:
    """Matched two-body correlation factor f2(r)."""

    box_length: float
    match_distance: float
    # Long-range phonon tail symmetrization:
    #   "product" -> f2 = C2 exp(-C3/r - C3/(L-r))      (original implementation)
    #   "sum"     -> f2 = C2 [exp(-C3/r) + exp(-C3/(L-r))]  (exact Astrakharchik form)
    tail_form: str = "product"

    def __post_init__(self) -> None:
        if self.box_length <= 0.0:
            raise ValueError("box_length must be positive.")
        if not (0.0 < self.match_distance < 0.5 * self.box_length):
            raise ValueError("match_distance must satisfy 0 < Rmatch < L/2.")
        if self.tail_form not in {"product", "sum"}:
            raise ValueError("tail_form must be 'product' or 'sum'.")

        up_match = float(self._short_derivatives(np.array([self.match_distance]))[0][0])
        if self.tail_form == "product":
            denom = self.match_distance ** -2 - (self.box_length - self.match_distance) ** -2
            c3 = up_match / denom
            log_c2 = 4.0 * c3 / self.box_length
            log_c1 = (
                log_c2
                - c3 / self.match_distance
                - c3 / (self.box_length - self.match_distance)
                - float(self._short_log(np.array([self.match_distance]))[0])
            )
        else:
            c3, log_c1, log_c2 = self._solve_sum_constants(up_match)

        object.__setattr__(self, "c3", float(c3))
        object.__setattr__(self, "log_c2", float(log_c2))
        object.__setattr__(self, "log_c1", float(log_c1))

    # --- Astrakharchik "sum" tail: f2_long = C2 [exp(-C3/r)+exp(-C3/(L-r))] ----
    def _sum_g(self, r, c3):
        L = self.box_length
        return np.exp(-c3 / r) + np.exp(-c3 / (L - r))

    def _sum_gp(self, r, c3):
        L = self.box_length
        return (c3 / r**2) * np.exp(-c3 / r) - (c3 / (L - r) ** 2) * np.exp(-c3 / (L - r))

    def _sum_gpp(self, r, c3):
        L = self.box_length
        t1 = c3 * np.exp(-c3 / r) * (-2.0 / r**3 + c3 / r**4)
        t2 = c3 * np.exp(-c3 / (L - r)) * (2.0 / (L - r) ** 3 - c3 / (L - r) ** 4)
        return t1 - t2

    def _solve_sum_constants(self, up_match: float):
        """Solve C3 so the log-derivative of f2 is continuous at Rmatch, then fix
        C1, C2 from continuity of f2 at Rmatch and f2(L/2)=1."""

        from scipy.optimize import brentq

        L = self.box_length
        Rm = self.match_distance

        def f(c3: float) -> float:  # up_long(Rm;c3) - up_short(Rm)
            return float(self._sum_gp(np.array([Rm]), c3)[0] /
                         self._sum_g(np.array([Rm]), c3)[0]) - up_match

        # Scan from small c3 for the first sign change (the physical root).
        c3_hi = max(50.0 * up_match * Rm * Rm, 50.0)
        grid = np.geomspace(1e-6, c3_hi, 400)
        vals = np.array([f(c) for c in grid])
        roots = np.where(np.signbit(vals[:-1]) != np.signbit(vals[1:]))[0]
        if roots.size == 0:
            raise ValueError(
                f"No C3 root for sum-tail Jastrow (Rmatch/L={Rm/L:.3f}); "
                "try a different match_distance_fraction."
            )
        i = int(roots[0])
        c3 = float(brentq(f, float(grid[i]), float(grid[i + 1])))

        g_half = float(self._sum_g(np.array([0.5 * L]), c3)[0])
        log_c2 = -np.log(g_half)                                 # f2(L/2)=1
        g_rm = float(self._sum_g(np.array([Rm]), c3)[0])
        log_c1 = (
            log_c2 + np.log(g_rm)
            - float(self._short_log(np.array([Rm]))[0])
        )                                                        # f2 continuous at Rm
        return c3, float(log_c1), float(log_c2)

    @classmethod
    def from_fraction(cls, box_length: float, fraction: float,
                      tail_form: str = "product") -> "PairJastrow":
        """Create a pair factor with Rmatch = fraction * L."""

        return cls(box_length=box_length, match_distance=fraction * box_length,
                   tail_form=tail_form)

    def log_value(self, r: Array | float) -> Array:
        r_arr = _asarray_1d(r)
        self._validate_r(r_arr)
        active = r_arr < 0.5 * self.box_length
        short = active & (r_arr < self.match_distance)
        long = active & ~short
        out = np.empty_like(r_arr, dtype=float)
        out[~active] = 0.0
        if np.any(short):
            out[short] = self.log_c1 + self._short_log(r_arr[short])
        if np.any(long):
            out[long] = self._long_log(r_arr[long])
        return out

    def derivatives(self, r: Array | float) -> tuple[Array, Array]:
        """Return d log(f2)/dr and d^2 log(f2)/dr^2."""

        r_arr = _asarray_1d(r)
        self._validate_r(r_arr)
        active = r_arr < 0.5 * self.box_length
        short = active & (r_arr < self.match_distance)
        long = active & ~short
        up = np.zeros_like(r_arr, dtype=float)
        upp = np.zeros_like(r_arr, dtype=float)
        if np.any(short):
            up[short], upp[short] = self._short_derivatives(r_arr[short])
        if np.any(long):
            up[long], upp[long] = self._long_derivatives(r_arr[long])
        return up, upp

    def _validate_r(self, r: Array) -> None:
        if np.any(r <= 0.0):
            raise ValueError("Pair distances must be positive.")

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

    def _long_log(self, r: Array) -> Array:
        if self.tail_form == "product":
            return self.log_c2 - self.c3 / r - self.c3 / (self.box_length - r)
        return self.log_c2 + np.log(self._sum_g(r, self.c3))

    def _long_derivatives(self, r: Array) -> tuple[Array, Array]:
        if self.tail_form == "product":
            up = self.c3 / r**2 - self.c3 / (self.box_length - r) ** 2
            upp = -2.0 * self.c3 / r**3 - 2.0 * self.c3 / (self.box_length - r) ** 3
            return up, upp
        g = self._sum_g(r, self.c3)
        gp = self._sum_gp(r, self.c3)
        gpp = self._sum_gpp(r, self.c3)
        up = gp / g
        upp = gpp / g - up * up
        return up, upp


@dataclass(frozen=True)
class TrialWavefunction:
    """Positive guiding wave function for gas or crystal DMC."""

    box: Box
    pair: PairJastrow
    phase: str = "gas"
    alpha: float = 0.0
    sites: Array | None = None

    def __post_init__(self) -> None:
        if self.phase not in {"gas", "solid"}:
            raise ValueError("phase must be 'gas' or 'solid'.")
        if self.phase == "gas":
            if self.sites is not None:
                raise ValueError("gas trial functions do not use lattice sites.")
            if self.alpha != 0.0:
                raise ValueError("gas trial functions require alpha=0.")
        else:
            if self.sites is None:
                raise ValueError("solid trial functions require lattice sites.")
            sites = np.asarray(self.sites, dtype=float)
            if sites.ndim != 2 or sites.shape[1] != 2:
                raise ValueError("sites must have shape (N, 2).")
            if self.alpha <= 0.0 or not isfinite(self.alpha):
                raise ValueError("solid localization alpha must be positive.")
            object.__setattr__(self, "sites", sites)

    def log_value(self, positions: Array) -> float:
        positions = self._positions(positions)
        _, r = pairwise_minimum_images(positions, self.box)
        iu = np.triu_indices(positions.shape[0], k=1)
        log_psi = float(np.sum(self.pair.log_value(r[iu])))
        if self.phase == "solid":
            assert self.sites is not None
            d_site = self.box.delta(positions, self.sites)
            log_psi -= float(self.alpha * np.sum(d_site * d_site))
        return log_psi

    def gradient_and_laplacian(self, positions: Array) -> tuple[Array, Array]:
        """Return grad_i log(Psi_T) and laplacian_i log(Psi_T)."""

        positions = self._positions(positions)
        n_particles = positions.shape[0]
        d, r = pairwise_minimum_images(positions, self.box)
        mask = ~np.eye(n_particles, dtype=bool)
        safe_r = np.where(mask, r, 1.0)

        up, upp = self.pair.derivatives(safe_r[mask])
        up_mat = np.zeros_like(r)
        upp_mat = np.zeros_like(r)
        up_mat[mask] = up
        upp_mat[mask] = upp

        coeff = np.zeros_like(r)
        coeff[mask] = up_mat[mask] / safe_r[mask]
        gradient = np.sum(coeff[:, :, None] * d, axis=1)
        laplacian = np.sum(upp_mat + np.where(mask, up_mat / safe_r, 0.0), axis=1)

        if self.phase == "solid":
            assert self.sites is not None
            d_site = self.box.delta(positions, self.sites)
            gradient += -2.0 * self.alpha * d_site
            # In two dimensions, laplacian of -alpha |r-r_cr|^2 is -4 alpha.
            laplacian += -4.0 * self.alpha

        return gradient, laplacian

    def potential_energy(self, positions: Array) -> float:
        """Pair potential sum in units hbar^2/(M r0^2).

        With r measured in r0 = M Cdd/(4 pi hbar^2), the Hamiltonian is
        H/E0 = -1/2 sum_i nabla_i^2 + sum_{j<k} 1/r_jk^3.
        """

        positions = self._positions(positions)
        _, r = pairwise_minimum_images(positions, self.box)
        iu = np.triu_indices(positions.shape[0], k=1)
        distances = r[iu]
        if np.any(distances <= 0.0):
            return float("inf")
        return float(np.sum(distances ** -3.0))

    def local_energy(self, positions: Array) -> float:
        """Evaluate E_L(R) = Psi_T(R)^(-1) H Psi_T(R)."""

        _, energy = self.local_quantities(positions)
        return energy

    def local_quantities(self, positions: Array) -> tuple[Array, float]:
        """Return grad log(Psi_T) and the local energy for one configuration."""

        gradient, laplacian = self.gradient_and_laplacian(positions)
        kinetic = -0.5 * float(np.sum(laplacian) + np.sum(gradient * gradient))
        return gradient, kinetic + self.potential_energy(positions)

    def _positions(self, positions: Array) -> Array:
        arr = np.asarray(positions, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("positions must have shape (N, 2).")
        if self.phase == "solid" and self.sites is not None and arr.shape[0] != self.sites.shape[0]:
            raise ValueError("solid positions and lattice sites must have the same N.")
        return arr


def make_trial(
    *,
    phase: str,
    box: Box,
    match_distance_fraction: float,
    alpha: float = 0.0,
    sites: Array | None = None,
    tail_form: str = "product",
) -> TrialWavefunction:
    """Construct the paper's guiding wave function from config values."""

    pair = PairJastrow.from_fraction(box.cutoff_length, match_distance_fraction,
                                     tail_form=tail_form)
    return TrialWavefunction(box=box, pair=pair, phase=phase, alpha=alpha, sites=sites)
