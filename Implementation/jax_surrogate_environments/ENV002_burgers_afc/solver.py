"""Pseudo-spectral solver for the forced viscous Burgers equation.

    u_t + (u^2 / 2)_x = nu * u_xx + F(x, t),    x in [0, 2*pi), periodic.

Space: Fourier (rfft), 2/3-rule dealiasing.
Time:  ETDRK4 (Cox & Matthews 2002) with the contour-integral coefficients of
       Kassam & Trefethen (2005). Diffusion is integrated exactly, so the only
       stability limit is the advective CFL condition dt * max|u| / dx < ~1.

All functions are pure JAX and can be jit-ed / vmap-ed.

Conventions (spatial means, so values do not depend on N):
    E   = 1/2 <u^2>                 kinetic energy
    eps = nu <u_x^2>                dissipation rate
    P   = <F u>                     power injected by a forcing F
    dE/dt = P_forcing + P_actuation - eps
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class Grid(NamedTuple):
    n: int                 # number of grid points (even)
    nu: float              # viscosity
    dt: float              # time step
    x: jax.Array           # (n,) grid points
    k: jax.Array           # (n//2+1,) wavenumbers (rfft layout)
    mask: jax.Array        # (n//2+1,) 2/3-rule dealiasing mask (1 = kept)
    weight: jax.Array      # (n//2+1,) Parseval weights (1 for k=0 & Nyquist, else 2)
    # ETDRK4 coefficients
    E: jax.Array
    E2: jax.Array
    Q: jax.Array
    f1: jax.Array
    f2: jax.Array
    f3: jax.Array


def make_grid(n: int, nu: float, dt: float, n_contour: int = 32) -> Grid:
    """Builds the grid and the ETDRK4 coefficients (computed once, in float64)."""
    assert n % 2 == 0, "n must be even"
    x = 2 * np.pi * np.arange(n) / n
    k = np.arange(n // 2 + 1, dtype=np.float64)
    mask = (k < n / 3).astype(np.float64)          # keep |k| < N/3
    weight = np.full_like(k, 2.0)
    weight[0] = 1.0
    weight[-1] = 1.0

    L = -nu * k**2
    hL = dt * L
    E = np.exp(hL)
    E2 = np.exp(hL / 2)
    r = np.exp(1j * np.pi * (np.arange(1, n_contour + 1) - 0.5) / n_contour)
    LR = hL[:, None] + r[None, :]
    Q = dt * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR**2)) / LR**3, axis=1))
    f2 = dt * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR**3, axis=1))
    f3 = dt * np.real(np.mean((-4 - 3 * LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3, axis=1))

    f32 = lambda a: jnp.asarray(a, dtype=jnp.float32)
    return Grid(n=n, nu=nu, dt=dt, x=f32(x), k=f32(k), mask=f32(mask),
                weight=f32(weight), E=f32(E), E2=f32(E2), Q=f32(Q),
                f1=f32(f1), f2=f32(f2), f3=f32(f3))


# ----------------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------------

def to_spectral(u: jax.Array, g: Grid) -> jax.Array:
    """Real field -> dealiased rfft coefficients."""
    return jnp.fft.rfft(u) * g.mask


def to_physical(u_hat: jax.Array, g: Grid) -> jax.Array:
    return jnp.fft.irfft(u_hat, n=g.n)


# ----------------------------------------------------------------------------
# Dynamics
# ----------------------------------------------------------------------------

def advection_hat(u_hat: jax.Array, g: Grid) -> jax.Array:
    """Spectral coefficients of -(u^2/2)_x, dealiased."""
    u = to_physical(u_hat, g)
    return -0.5j * g.k * jnp.fft.rfft(u * u) * g.mask


def etdrk4_step(u_hat: jax.Array, force_hat: jax.Array, g: Grid) -> jax.Array:
    """One ETDRK4 step. `force_hat` is held constant over the step."""
    N = lambda v: advection_hat(v, g) + force_hat
    Nv = N(u_hat)
    a = g.E2 * u_hat + g.Q * Nv
    Na = N(a)
    b = g.E2 * u_hat + g.Q * Na
    Nb = N(b)
    c = g.E2 * a + g.Q * (2 * Nb - Nv)
    Nc = N(c)
    return g.E * u_hat + g.f1 * Nv + 2 * g.f2 * (Na + Nb) + g.f3 * Nc


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------

def _inner(a_hat: jax.Array, b_hat: jax.Array, g: Grid) -> jax.Array:
    """Spatial mean <a b> computed in spectral space, per wavenumber."""
    return g.weight * jnp.real(jnp.conj(a_hat) * b_hat) / g.n**2


def energy(u_hat, g):
    return 0.5 * jnp.sum(_inner(u_hat, u_hat, g))


def energy_spectrum(u_hat, g):
    """E(k), with sum_k E(k) = E."""
    return 0.5 * _inner(u_hat, u_hat, g)


def dissipation(u_hat, g):
    return g.nu * jnp.sum(g.k**2 * _inner(u_hat, u_hat, g))


def power(force_hat, u_hat, g):
    """<F u>, the power a forcing injects into the flow."""
    return jnp.sum(_inner(u_hat, force_hat, g))


def transfer_spectrum(u_hat, g):
    """Nonlinear energy transfer T(k). sum_k T(k) = 0 to round-off."""
    return _inner(u_hat, advection_hat(u_hat, g), g)


def energy_flux(u_hat, g):
    """Pi(K) = -sum_{k<=K} T(k): energy flux through wavenumber K (>0 = forward)."""
    return -jnp.cumsum(transfer_spectrum(u_hat, g))


def cfl(u_hat, g):
    u = to_physical(u_hat, g)
    return jnp.max(jnp.abs(u)) * g.dt * g.n / (2 * np.pi)
