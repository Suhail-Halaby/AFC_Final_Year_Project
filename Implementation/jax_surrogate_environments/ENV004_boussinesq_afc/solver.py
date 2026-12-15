"""Pseudo-spectral solver for Peregrine's (1967) variable-depth Boussinesq equations.

In the frame of the topography, a current U flows over the bed z = -h(x),
h(x) = 1 - b(x). Units: g = 1, far-field depth h0 = 1, so U is the Froude number.

    eta_t + [(h + eta) u]_x = q - sigma (eta)
    u_t + u u_x + eta_x = B (u_t + U0 u_x) - p_x - q+ u / (h + eta)
                          - cf u|u| / (h + eta) - sigma (u - U)
    B v = h/2 (h v)_xx - h^2/6 v_xx                 (non-hydrostatic pressure)

Peregrine derived his equations for water at rest far away, and the u_t in his
dispersive terms is the vertical acceleration in that frame. In the frame of
the obstacle the far field moves at U0, so the same term becomes
B (u_t + U0 u_x) (the lab-frame time derivative written in obstacle-frame
variables). Without this correction waves riding on the current have the
wrong dispersion relation: omega - U0 k must equal +- k / sqrt(1 + k^2/3).
Bed-motion terms of Wu's (1987) moving-topography model are O(mu b) and are
neglected, consistent with the weakly nonlinear, weakly dispersive scaling.

    eta       free-surface elevation        u      depth-averaged velocity
    q         bed mass source (blowing > 0) p      surface pressure
              q+ = max(q, 0): blown fluid enters with no horizontal momentum
              and must be accelerated by the flow; sucked fluid leaves with
              the local velocity, so suction has no such term.
    sigma(x)  sponge (relaxation) layers at both ends of the periodic domain,
              which absorb outgoing waves and restore the uniform stream U.

Space: Fourier on [0, L) with 2/3-rule dealiasing. Because h(x) does not change
in time, (I - B)^{-1} is built once (float64, then stored float32) and applied
as a matrix product. Time: classical RK4. Dispersion bounds the frequencies of
short waves, so the problem is not stiff and an explicit scheme is enough.

All functions are pure JAX and can be jit-ed / vmap-ed. The state is a (2, n)
array [eta, u] in physical space.

Diagnostics (integrals over the domain, per unit width, rho = g = 1):
    drag   D = int (eta + p) b_x dx + int max(-q, 0) u dx - int p eta_x dx
             wave resistance on the topography, plus the momentum that suction
             slots swallow (the "ram drag" of an intake), plus the wave
             resistance of a surface-pressure device carried with the obstacle
    P_act    = int [q eta + min(q, 0) u^2/2] dx - int p eta_t dx (see actuator_power)
    E_w      = int 1/2 eta^2 + 1/2 h (u - U)^2 dx   wave energy relative to the stream
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class Grid(NamedTuple):
    n: int                 # grid points (even)
    length: float          # domain length L (in depths)
    dt: float              # RK4 step
    dx: float
    x: jax.Array           # (n,) grid points
    k: jax.Array           # (n//2+1,) wavenumbers 2*pi*m/L (rfft layout)
    mask: jax.Array        # (n//2+1,) 2/3-rule dealiasing mask
    h: jax.Array           # (n,) still-water depth h = 1 - b
    b: jax.Array           # (n,) topography height
    bx: jax.Array          # (n,) topography slope
    sigma: jax.Array       # (n,) sponge strength
    minv: jax.Array        # (n, n) (I - B)^{-1}, already composed with the dealiasing filter
    gmat: jax.Array        # (n, n) (I - B)^{-1} B d/dx (frame-correction operator)
    friction: float        # quadratic bed-friction coefficient cf
    frame_speed: float     # U0: speed of the far field in the obstacle frame


def wavenumbers(n: int, length: float) -> np.ndarray:
    return 2 * np.pi * np.arange(n // 2 + 1) / length


def sponge_profile(x: np.ndarray, length: float, width: float, strength: float,
                   ramp: float = 1.0) -> np.ndarray:
    """Absorbing layers of `width` at both ends of [0, L): a smooth (raised-cosine)
    ramp over the inner `ramp` fraction of the layer, then full strength.

    Gentle layers reflect least (validate.py measures this). A known limit: for
    F > 1 an upstream soliton that the layer weakens becomes slower than the
    current and drifts back out, so part of it re-enters the working region.
    For F <= 1 every soliton keeps moving upstream and is absorbed."""
    d = np.minimum(x, length - x)                    # distance to the periodic seam
    r = np.clip((width - d) / (ramp * width), 0.0, 1.0)
    return strength * 0.5 * (1 - np.cos(np.pi * r))


def spectral_matrices(n: int, length: float):
    """Dense float64 matrices for the dealiasing filter P and the second derivative D2."""
    m = np.fft.fftfreq(n, d=1.0 / n)
    kf = 2 * np.pi * m / length
    keep = (np.abs(m) < n / 3).astype(np.float64)
    I = np.eye(n)
    F = np.fft.fft(I, axis=0)
    P = np.real(np.fft.ifft(keep[:, None] * F, axis=0))
    D2 = np.real(np.fft.ifft((-(kf**2) * keep)[:, None] * F, axis=0))
    return P, D2


def dispersion_operator(h: np.ndarray, length: float) -> np.ndarray:
    """Dense B with B v = P[h/2 (h v)_xx - h^2/6 v_xx] (float64)."""
    n = h.size
    P, D2 = spectral_matrices(n, length)
    B = 0.5 * h[:, None] * (D2 * h[None, :]) - (h**2 / 6.0)[:, None] * D2
    return P @ B


def make_grid(n: int, length: float, dt: float, b: np.ndarray,
              sponge_width: float, sponge_strength: float, friction: float = 0.0,
              frame_speed: float = 0.0) -> Grid:
    """Builds the grid. `b` is the topography on the grid (float64 array, b < 1)."""
    assert n % 2 == 0, "n must be even"
    x = length * np.arange(n) / n
    b = np.asarray(b, dtype=np.float64)
    h = 1.0 - b
    if h.min() <= 0.05:
        raise ValueError(f"min depth {h.min():.3f}: topography must stay submerged (b < 0.95)")
    k = wavenumbers(n, length)
    mask = (np.arange(n // 2 + 1) < n / 3).astype(np.float64)
    bx = np.fft.irfft(1j * k * mask * np.fft.rfft(b), n=n)
    P, _ = spectral_matrices(n, length)
    B = dispersion_operator(h, length)
    A = np.eye(n) - B
    minv = np.linalg.solve(A, P)                     # (I - B)^{-1} P
    mfull = np.fft.fftfreq(n, d=1.0 / n)
    D1 = np.real(np.fft.ifft((1j * 2 * np.pi * mfull / length * (np.abs(mfull) < n / 3))[:, None]
                             * np.fft.fft(np.eye(n), axis=0), axis=0))
    gmat = np.linalg.solve(A, B @ D1)                # (I - B)^{-1} B d/dx
    sigma = sponge_profile(x, length, sponge_width, sponge_strength)
    f32 = lambda a: jnp.asarray(a, dtype=jnp.float32)
    return Grid(n=n, length=float(length), dt=float(dt), dx=float(length / n), x=f32(x),
                k=f32(k), mask=f32(mask), h=f32(h), b=f32(b), bx=f32(bx), sigma=f32(sigma),
                minv=f32(minv), gmat=f32(gmat), friction=float(friction),
                frame_speed=float(frame_speed))


# ----------------------------------------------------------------------------
# Spectral helpers
# ----------------------------------------------------------------------------

def ddx(f: jax.Array, g: Grid) -> jax.Array:
    return jnp.fft.irfft(1j * g.k * g.mask * jnp.fft.rfft(f), n=g.n)


def dealias(f: jax.Array, g: Grid) -> jax.Array:
    return jnp.fft.irfft(g.mask * jnp.fft.rfft(f), n=g.n)


# ----------------------------------------------------------------------------
# Dynamics
# ----------------------------------------------------------------------------

def rhs(state: jax.Array, U, q: jax.Array, p: jax.Array, g: Grid) -> jax.Array:
    """Time derivative of [eta, u]. U: target stream speed in the sponges (scalar)."""
    eta, u = state[0], state[1]
    d = g.h + eta
    eta_t = -ddx(d * u, g) + q - g.sigma * eta
    R = (-u * ddx(u, g) - ddx(eta + p, g) - jnp.maximum(q, 0.0) * u / d
         - g.friction * u * jnp.abs(u) / d - g.sigma * (u - U))
    u_t = g.minv @ R + g.frame_speed * (g.gmat @ u)  # (I - B) u_t = P R + U0 B u_x
    return jnp.stack([dealias(eta_t, g), u_t])


def rk4_step(state, U, q, p, g: Grid):
    f = lambda s: rhs(s, U, q, p, g)
    k1 = f(state)
    k2 = f(state + 0.5 * g.dt * k1)
    k3 = f(state + 0.5 * g.dt * k2)
    k4 = f(state + g.dt * k3)
    return state + g.dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def uniform_stream(U, g: Grid) -> jax.Array:
    """Undisturbed state (no topography response yet): eta = 0, u = U."""
    return jnp.stack([jnp.zeros(g.n), jnp.full(g.n, U)]).astype(jnp.float32)


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------

def drag(state, q, p, g: Grid):
    """x-force on the obstacle and the actuators attached to it:
      bed pressure (eta + p, hydrostatic) on the slope b_x,
      + horizontal momentum carried into suction slots (ram drag),
      - int p eta_x: the force of the water surface on a surface-pressure device
        (the surface normal out of the water is (-eta_x, 1))."""
    eta, u = state[0], state[1]
    return (jnp.sum((eta + p) * g.bx) + jnp.sum(jnp.maximum(-q, 0.0) * u)
            - jnp.sum(p * ddx(eta, g))) * g.dx


def actuator_power(state, U, q, p, g: Grid):
    """Power the actuators put into the flow (shallow-water energy, leading order).

    Bed source: blown fluid enters at rest against the bed pressure, so it brings
    head eta (pressure + potential energy at the bed); sucked fluid takes out
    eta + u^2/2. With zero net flux the depth term cancels.
    Surface pressure: work -int p eta_t dx done on the moving surface.
    """
    eta, u = state[0], state[1]
    eta_t = -ddx((g.h + eta) * u, g) + q
    head = eta + jnp.where(q < 0, 0.5 * u**2, 0.0)
    return (jnp.sum(q * head) - jnp.sum(p * eta_t)) * g.dx


def wave_energy(state, U, g: Grid):
    eta, u = state[0], state[1]
    return 0.5 * jnp.sum(eta**2 + g.h * (u - U) ** 2) * g.dx


def mass(state, g: Grid):
    return jnp.sum(state[0]) * g.dx


def cfl(state, g: Grid):
    """Advective CFL number of the eta equation: max|u| dt k_max."""
    kmax = jnp.max(g.k * g.mask)
    return jnp.max(jnp.abs(state[1])) * g.dt * kmax


def linear_frequency(k, U=0.0, h=1.0):
    """Peregrine dispersion relation about a uniform current: omega = U k +- k sqrt(h)/sqrt(1+(kh)^2/3)."""
    c = np.sqrt(h) / np.sqrt(1 + (k * h) ** 2 / 3)
    return U * k + k * c, U * k - k * c
