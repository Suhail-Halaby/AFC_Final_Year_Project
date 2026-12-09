"""Pseudo-spectral solver for the forced Kuramoto-Sivashinsky equation.

    u_t + u u_x + u_xx + u_xxxx = F(x, t),    x in [0, L), periodic.

Space: Fourier (rfft) with wavenumbers k_m = 2 pi m / L, 2/3-rule dealiasing.
Time:  ETDRK4 (Cox & Matthews 2002) with the contour-integral coefficients of
       Kassam & Trefethen (2005). The stiff linear operator k^2 - k^4 is
       integrated exactly, so dt is limited by accuracy, not by the k^4 term.

All functions are pure JAX and can be jit-ed / vmap-ed.

Conventions (spatial means, so values do not depend on N or L):
    E      = 1/2 <u^2>          kinetic energy
    P_prod = <u_x^2>            production by the anti-diffusion term (+u_xx)
    D      = <u_xx^2>           dissipation by hyperdiffusion (+u_xxxx)
    P      = <F u>              power injected by a forcing F
    dE/dt  = P_prod - D + P_actuation        (u u_x conserves energy exactly)
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class Grid(NamedTuple):
    n: int                 # number of grid points (even)
    length: float          # domain length L
    dt: float              # time step
    x: jax.Array           # (n,) grid points
    k: jax.Array           # (n//2+1,) wavenumbers 2 pi m / L (rfft layout)
    lin: jax.Array         # (n//2+1,) linear operator k^2 - k^4
    mask: jax.Array        # (n//2+1,) 2/3-rule dealiasing mask (1 = kept)
    weight: jax.Array      # (n//2+1,) Parseval weights (1 for m=0 & Nyquist, else 2)
    # ETDRK4 coefficients
    E: jax.Array
    E2: jax.Array
    Q: jax.Array
    f1: jax.Array
    f2: jax.Array
    f3: jax.Array


def wavenumbers(n: int, length: float) -> np.ndarray:
    return 2 * np.pi * np.arange(n // 2 + 1, dtype=np.float64) / length


def make_grid(n: int, length: float, dt: float, n_contour: int = 64, dtype=jnp.float32) -> Grid:
    """Builds the grid and the ETDRK4 coefficients (computed in float64, stored as
    `dtype`; pass jnp.float64 inside an x64 context for precision studies)."""
    assert n % 2 == 0, "n must be even"
    x = length * np.arange(n) / n
    m = np.arange(n // 2 + 1)
    k = wavenumbers(n, length)
    mask = (m < n / 3).astype(np.float64)          # keep |m| < N/3
    weight = np.full_like(k, 2.0)
    weight[0] = 1.0
    weight[-1] = 1.0

    L = k**2 - k**4
    hL = dt * L
    E = np.exp(hL)
    E2 = np.exp(hL / 2)
    r = np.exp(1j * np.pi * (np.arange(1, n_contour + 1) - 0.5) / n_contour)
    LR = hL[:, None] + r[None, :]
    Q = dt * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR**2)) / LR**3, axis=1))
    f2 = dt * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR**3, axis=1))
    f3 = dt * np.real(np.mean((-4 - 3 * LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3, axis=1))

    f32 = lambda a: jnp.asarray(a, dtype=dtype)
    return Grid(n=n, length=float(length), dt=float(dt), x=f32(x), k=f32(k), lin=f32(L),
                mask=f32(mask), weight=f32(weight), E=f32(E), E2=f32(E2), Q=f32(Q),
                f1=f32(f1), f2=f32(f2), f3=f32(f3))


# ----------------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------------

def to_spectral(u: jax.Array, g: Grid) -> jax.Array:
    """Real field -> dealiased rfft coefficients."""
    return jnp.fft.rfft(u) * g.mask


def to_physical(u_hat: jax.Array, g: Grid) -> jax.Array:
    return jnp.fft.irfft(u_hat, n=g.n)


def derivative_hat(u_hat: jax.Array, g: Grid, order: int = 1) -> jax.Array:
    return (1j * g.k) ** order * u_hat


# ----------------------------------------------------------------------------
# Dynamics
# ----------------------------------------------------------------------------

def advection_hat(u_hat: jax.Array, g: Grid) -> jax.Array:
    """Spectral coefficients of -u u_x = -(u^2/2)_x, dealiased."""
    u = to_physical(u_hat, g)
    return -0.5j * g.k * jnp.fft.rfft(u * u) * g.mask


def rhs_hat(u_hat: jax.Array, force_hat: jax.Array, g: Grid) -> jax.Array:
    """Full right-hand side du_hat/dt (used for residuals and checks)."""
    return g.lin * u_hat + advection_hat(u_hat, g) + force_hat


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


def integrate(u_hat: jax.Array, g: Grid, n_steps: int, force_hat=None) -> jax.Array:
    """Advances n_steps with constant forcing (default: none)."""
    fh = jnp.zeros_like(u_hat) if force_hat is None else force_hat
    return jax.lax.fori_loop(0, n_steps, lambda i, v: etdrk4_step(v, fh, g), u_hat)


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


def production(u_hat, g):
    """<u_x^2>: energy injected by the anti-diffusive +u_xx term."""
    return jnp.sum(g.k**2 * _inner(u_hat, u_hat, g))


def dissipation(u_hat, g):
    """<u_xx^2>: energy removed by the hyperdiffusive +u_xxxx term."""
    return jnp.sum(g.k**4 * _inner(u_hat, u_hat, g))


def power(force_hat, u_hat, g):
    """<F u>, the power a forcing injects into the flow."""
    return jnp.sum(_inner(u_hat, force_hat, g))


def mean(u_hat, g):
    return jnp.real(u_hat[0]) / g.n


def transfer_spectrum(u_hat, g):
    """Nonlinear energy transfer T(k). sum_k T(k) = 0 to round-off."""
    return _inner(u_hat, advection_hat(u_hat, g), g)


def energy_flux(u_hat, g):
    """Pi(K) = -sum_{k<=K} T(k): energy flux through wavenumber K (>0 = to small scales)."""
    return -jnp.cumsum(transfer_spectrum(u_hat, g))


def orbit_distance2(u_hat, e_hat, g, upsample: int = 4):
    """min over shifts s of <(u(x) - e(x - s))^2>: squared distance to the
    translation group orbit of e. Shifts are resolved to dx / upsample."""
    m = g.n * upsample
    corr = jnp.fft.irfft(u_hat * jnp.conj(e_hat), n=m) * m / g.n**2
    uu = jnp.sum(_inner(u_hat, u_hat, g))
    ee = jnp.sum(_inner(e_hat, e_hat, g))
    return jnp.maximum(uu + ee - 2 * jnp.max(corr), 0.0)


# ----------------------------------------------------------------------------
# Equilibria (numpy / scipy, float64; run once at construction)
# ----------------------------------------------------------------------------

def _rhs_np(u_hat, k, mask, n):
    u = np.fft.irfft(u_hat, n=n)
    return (k**2 - k**4) * u_hat - 0.5j * k * np.fft.rfft(u * u) * mask


def find_equilibria(n: int, length: float, n_modes: int | None = None, tol: float = 1e-10):
    """Non-trivial equilibria in the antisymmetric subspace u(-x) = -u(x).

    Working in that subspace removes the translation symmetry, so Newton's
    Jacobian is non-singular. Returns a list of dicts sorted by dominant
    wavenumber index: {'u_hat' (complex128, rfft layout), 'energy', 'm_dom',
    'residual'}. At L = 22 these are the E1, E2, E3 of Cvitanovic et al. (2010).
    """
    from scipy.optimize import fsolve

    k = wavenumbers(n, length)
    m = np.arange(n // 2 + 1)
    mask = (m < n / 3).astype(np.float64)
    K = int(mask.sum()) - 1 if n_modes is None else n_modes   # sine modes 1..K

    def b_to_hat(b):
        h = np.zeros(n // 2 + 1, complex)
        h[1:K + 1] = -0.5j * n * b          # u = sum b_m sin(k_m x)
        return h

    def F(b):
        return -np.imag(_rhs_np(b_to_hat(b), k, mask, n)[1:K + 1]) * 2 / n

    found = []
    m_unstable = int(np.floor(length / (2 * np.pi)))
    rng = np.random.default_rng(0)
    for m0 in range(1, max(m_unstable, 1) + 1):
        for amp in (0.5, 1.0, 2.0, 3.0):
            for trial in range(4):
                b0 = 0.05 * rng.standard_normal(K)
                b0[m0 - 1] += amp * (1 if trial % 2 == 0 else -1)
                b, info, ier, _ = fsolve(F, b0, full_output=True, xtol=1e-13)
                res = np.max(np.abs(F(b)))
                if ier != 1 or res > tol or np.max(np.abs(b)) < 1e-3:
                    continue
                h = b_to_hat(b)
                u = np.fft.irfft(h, n=n)
                e = 0.5 * np.mean(u**2)
                # Deduplicate up to translation (energy + spectrum magnitude).
                spec = np.abs(h)
                if any(abs(e - f["energy"]) < 1e-6 * max(e, 1) and
                       np.allclose(spec, np.abs(f["u_hat"]), atol=1e-5 * n) for f in found):
                    continue
                found.append(dict(u_hat=h, energy=e, residual=res,
                                  m_dom=int(np.argmax(spec[1:]) + 1)))
    found.sort(key=lambda f: (f["m_dom"], f["energy"]))
    return found
