"""Generalized 2D Ewald summation for the 1/r^3 dipole potential.

The periodic potential energy of N particles interacting via 1/r^3 in an
orthorhombic cell (Lx, Ly) with all periodic images.  Although the 2D 1/r^3
lattice sum is absolutely convergent, its slow 1/r^3 decay makes a direct image
sum impractical; Ewald splits it into a fast real-space part and a fast
reciprocal-space part, giving the *exact* periodic energy with no cutoff/tail
error (this is what removes the cell-shape / g2-tail problems).

Split using   1/r^3 = (1/Gamma(3/2)) \int_0^inf t^{1/2} e^{-r^2 t} dt,  cut at t=eta^2:
  phi_short(r) = Gamma(3/2, eta^2 r^2) / (Gamma(3/2) r^3)  = gammaincc(3/2, eta^2 r^2)/r^3
  reciprocal kernel  I(G) = 2 eta e^{-G^2/4eta^2} - sqrt(pi) G erfc(G/2eta)
  U = U_short + (sqrt(pi)/A) sum_{G!=0} I(G) |rho(G)|^2
        + 2 sqrt(pi) eta N^2 / A            (G=0 background)
        - 2 N eta^3 / (3 sqrt(pi))          (self term)
The result is independent of the Ewald parameter eta (checked numerically) and,
for a perfect triangular lattice, equals the classical value 4.446 (n r0^2)^{3/2}.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaincc, erfc


def ewald_energy_np(pos: np.ndarray, lengths, eta: float | None = None,
                    r_shells: int = 6, g_shells: int = 10) -> float:
    """Total 1/r^3 periodic potential energy of one configuration (NumPy)."""
    pos = np.asarray(pos, dtype=float)
    Lx, Ly = float(lengths[0]), float(lengths[1])
    N = pos.shape[0]
    A = Lx * Ly
    if eta is None:
        eta = np.sqrt(np.pi) / np.sqrt(A)

    dr = pos[:, None, :] - pos[None, :, :]            # (N,N,2)
    dr = dr - np.array([Lx, Ly]) * np.rint(dr / np.array([Lx, Ly]))   # min-image
    eye = np.eye(N, dtype=bool)

    # phi_short(r) = Gamma(3/2,(eta r)^2)/(Gamma(3/2) r^3)
    #             = [erfc(eta r) + (2/sqrt(pi)) eta r exp(-(eta r)^2)] / r^3   (closed form)
    def phi_short(r):
        z = eta * r
        return (erfc(z) + (2.0 / np.sqrt(np.pi)) * z * np.exp(-(z ** 2))) / r ** 3

    # --- real-space (screened) sum over near images (rs small: large eta screens fast) ---
    u_short = 0.0
    for kx in range(-r_shells, r_shells + 1):
        for ky in range(-r_shells, r_shells + 1):
            d = dr + np.array([kx * Lx, ky * Ly])
            r = np.linalg.norm(d, axis=-1)
            if kx == 0 and ky == 0:
                r_safe = np.where(eye, 1.0, r)
                phi = np.where(eye, 0.0, phi_short(r_safe))
            else:
                phi = phi_short(r)
            u_short += 0.5 * np.sum(phi)

    # --- reciprocal-space sum ---
    u_rec = 0.0
    for mx in range(-g_shells, g_shells + 1):
        for my in range(-g_shells, g_shells + 1):
            if mx == 0 and my == 0:
                continue
            G = np.array([2 * np.pi * mx / Lx, 2 * np.pi * my / Ly])
            Gn = np.sqrt(G @ G)
            I_G = 2 * eta * np.exp(-(Gn ** 2) / (4 * eta ** 2)) - np.sqrt(np.pi) * Gn * erfc(Gn / (2 * eta))
            rho = np.sum(np.exp(1j * (pos @ G)))
            u_rec += (np.sqrt(np.pi) / A) * I_G * (rho.real ** 2 + rho.imag ** 2)

    u_g0 = 2 * np.sqrt(np.pi) * eta * N ** 2 / A
    u_self = -2 * N * eta ** 3 / (3 * np.sqrt(np.pi))
    return float(u_short + u_rec + u_g0 + u_self)
