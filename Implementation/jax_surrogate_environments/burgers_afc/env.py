"""Burgers active-flow-control environment for DiscoRL.

A cheap surrogate for wake control. It keeps three properties of turbulent wakes:
  * energy enters at large scales, cascades to small scales and is dissipated
    in shocks (an inter-scale transfer you can measure through T(k) and Pi(k));
  * the "body" is a time-correlated large-scale forcing (an Ornstein-Uhlenbeck
    process, correlation time tau_f) that the agent cannot see, which plays the
    role of coherent shedding;
  * the agent sees a few point sensors and drives a few localised actuators.

Drag proxy
----------
The power the body injects into the flow, P_in = <f u>, plays the role of
drag x U_inf. On average P_in = eps + (energy the actuators extract). The
default reward is the AFC "net power saving":

    r = -(P_in + max(P_act, 0) - P_ref) / P_ref  -  lambda * (active actuators)

P_act = <a u> is the power the actuators put into the flow. It's charged when
positive and not credited when negative. P_ref is the uncontrolled mean, so
r is about 0 with no control and > 0 when the agent reduces drag by more than
it spends. Alternative reward modes are
'dissipation' (eps) and 'energy' (E).

Interface
---------
`BurgersAFC` follows the single-stream interface of disco_rl's jittable envs
(see disco_rl/environments/jittable_envs.py: _SingleStreamCatch):
    num_actions, initial_state(rng), episode_reset(rng, state),
    step(rng, state, action), is_terminal(state), render(state), reward(state)
so it plugs into `BatchedJittableEnvironment`. Use `make_disco_env` for that.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from burgers_afc import solver as S

DEFAULTS: dict[str, Any] = dict(
    # --- numerics ---
    n=128,                  # grid points (2/3 dealiasing -> modes k < n/3)
    nu=0.05,                # viscosity; resolved at n=128. For nu=0.02 use n=256.
    dt=0.01,                # solver step (advective CFL ~0.4 at u_max ~ 2.5)
    substeps=10,            # solver steps per agent action -> control dt = 0.1
    # --- body / disturbance forcing (OU process on modes 1..forcing_kmax) ---
    forcing_kmax=3,
    forcing_std=1.0,        # stationary std of each Fourier component
    forcing_tau=1.0,        # correlation time (~ "shedding" timescale)
    # --- actuators ---
    n_actuators=4,
    actuator_width=0.5,     # Gaussian width (radians); must be >> dx
    actuator_amp=2.0,       # peak forcing per actuator (body forcing rms ~1.7)
    action_mode="joint",    # 'joint': 3**n_act sign patterns; 'single': 2*n_act+1
    # --- sensors / observation ---
    n_sensors=8,
    obs_mode="sensors",     # 'sensors' (partial obs) | 'full' (whole field)
    # --- reward ---
    reward_mode="drag",     # 'drag' (P_in) | 'dissipation' | 'energy'
    actuation_cost=0.02,    # lambda, per active actuator, in units of the reference
    # --- episodes ---
    episode_len=200,        # agent steps (= 20 time units with defaults)
    # --- initial-state bank & calibration (run once in __init__) ---
    bank_runs=64,           # independent uncontrolled runs (vmapped; sets P_ref to ~1%)
    bank_per_run=8,         # snapshots saved per run -> bank of 512 states
    spinup_time=40.0,
    snapshot_every=10.0,    # time between saved snapshots (>> forcing_tau)
    seed=0,
    # Supply these to skip calibration (the bank is still generated).
    p_ref=None, eps_ref=None, e_ref=None, u_ref=None,
)


def _action_table(n_act: int, mode: str) -> np.ndarray:
    """Rows are actions, columns are actuator signs in {-1, 0, +1}. Row 0 = off."""
    if mode == "single":
        rows = [np.zeros(n_act)]
        for j in range(n_act):
            for s in (+1, -1):
                r = np.zeros(n_act)
                r[j] = s
                rows.append(r)
        return np.stack(rows)
    if mode == "joint":
        digit_to_sign = {0: 0.0, 1: 1.0, 2: -1.0}
        rows = [[digit_to_sign[d] for d in combo]
                for combo in itertools.product(range(3), repeat=n_act)]
        return np.asarray(rows)
    raise ValueError(f"unknown action_mode {mode!r}")


class BurgersAFC:
    """Single-stream Burgers flow-control environment (jittable)."""

    def __init__(self, **settings):
        unknown = set(settings) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        c = {**DEFAULTS, **settings}
        self.cfg = c
        g = S.make_grid(c["n"], c["nu"], c["dt"])
        self.grid = g
        n, nk = c["n"], c["n"] // 2 + 1
        x = np.asarray(g.x, dtype=np.float64)
        self._ctrl_dt = c["dt"] * c["substeps"]

        # Forcing: OU on cos/sin coefficients of modes 1..kf.
        self._kf = c["forcing_kmax"]
        self._rho = math.exp(-self._ctrl_dt / c["forcing_tau"])
        self._ou_noise = c["forcing_std"] * math.sqrt(1.0 - self._rho**2)

        # Actuators: zero-mean periodic Gaussian bumps, stored spectrally.
        xa = 2 * np.pi * (np.arange(c["n_actuators"]) + 0.5) / c["n_actuators"]
        d = (x[None, :] - xa[:, None] + np.pi) % (2 * np.pi) - np.pi
        bumps = np.exp(-0.5 * (d / c["actuator_width"]) ** 2)
        bumps -= bumps.mean(axis=1, keepdims=True)
        bumps /= np.abs(bumps).max(axis=1, keepdims=True)
        self._act_hat = jnp.asarray(np.fft.rfft(bumps, axis=1) * np.asarray(g.mask),
                                    dtype=jnp.complex64)
        self.actuator_positions = xa
        self._actions = jnp.asarray(_action_table(c["n_actuators"], c["action_mode"]),
                                    dtype=jnp.float32)

        # Sensors: on grid points, offset from actuators by half a spacing.
        self._sensor_idx = jnp.asarray(
            (np.arange(c["n_sensors"]) * n) // c["n_sensors"], dtype=jnp.int32)
        self.sensor_positions = x[np.asarray(self._sensor_idx)]

        assert c["reward_mode"] in ("drag", "dissipation", "energy")
        assert c["obs_mode"] in ("sensors", "full")
        self._u_ref = 1.0  # temporary until calibration

        self._build_bank_and_calibrate()

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def num_actions(self) -> int:
        return int(self._actions.shape[0])

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _forcing_hat(self, f: jax.Array) -> jax.Array:
        """f: (kf, 2) cos/sin amplitudes -> rfft coefficients."""
        n = self.cfg["n"]
        coef = 0.5 * n * (f[:, 0] - 1j * f[:, 1])
        out = jnp.zeros(n // 2 + 1, dtype=jnp.complex64)
        return out.at[1:self._kf + 1].set(coef.astype(jnp.complex64))

    def _advance(self, u_hat, f, signs):
        """Integrates one control interval. Returns new u_hat and mean diagnostics."""
        g = self.grid
        fb_hat = self._forcing_hat(f)
        fa_hat = (signs * self.cfg["actuator_amp"]).astype(jnp.complex64) @ self._act_hat

        def diag(u):
            return jnp.stack([S.power(fb_hat, u, g), S.power(fa_hat, u, g),
                              S.dissipation(u, g), S.energy(u, g)])

        def body(u, _):
            return S.etdrk4_step(u, fb_hat + fa_hat, g), diag(u)

        d_start = diag(u_hat)
        u_hat, diags = jax.lax.scan(body, u_hat, None, length=self.cfg["substeps"])
        # Trapezoid-rule time average over the interval: [P_in, P_act, eps, E]
        mean = (diags.sum(axis=0) - 0.5 * d_start + 0.5 * diag(u_hat)) / self.cfg["substeps"]
        return u_hat, mean

    def _ou_update(self, rng, f):
        return self._rho * f + self._ou_noise * jax.random.normal(rng, f.shape)

    def _make_state(self, u_hat, f):
        return dict(u_hat=u_hat.astype(jnp.complex64), f=f.astype(jnp.float32),
                    t=jnp.zeros((), jnp.int32), reward=jnp.zeros((), jnp.float32),
                    diag=jnp.zeros(4, jnp.float32))

    def _build_bank_and_calibrate(self):
        c, g = self.cfg, self.grid
        R = c["bank_runs"]
        key = jax.random.PRNGKey(c["seed"])
        k_u, k_f, key = jax.random.split(key, 3)
        # Random smooth initial field + stationary forcing sample.
        u0 = 0.1 * jax.random.normal(k_u, (R, c["n"]))
        u0_hat = jax.vmap(lambda u: S.to_spectral(u, g) * (g.k <= 4))(u0)
        f0 = c["forcing_std"] * jax.random.normal(k_f, (R, self._kf, 2))
        zero = jnp.zeros(c["n_actuators"])

        def ctrl_step(carry, rng):
            u, f = carry
            u, d = self._advance(u, f, zero)
            return (u, self._ou_update(rng, f)), d

        def run(u, f, rng, n_steps):
            (u, f), d = jax.lax.scan(ctrl_step, (u, f), jax.random.split(rng, n_steps))
            return u, f, d

        n_spin = int(round(c["spinup_time"] / self._ctrl_dt))
        n_snap = int(round(c["snapshot_every"] / self._ctrl_dt))
        run_spin = jax.jit(jax.vmap(lambda u, f, r: run(u, f, r, n_spin)))
        run_snap = jax.jit(jax.vmap(lambda u, f, r: run(u, f, r, n_snap)))

        u, f, _ = run_spin(u0_hat, f0, jax.random.split(key, R))
        bank_u, bank_f, diags = [], [], []
        for i in range(c["bank_per_run"]):
            key, sub = jax.random.split(key)
            u, f, d = run_snap(u, f, jax.random.split(sub, R))
            bank_u.append(u)
            bank_f.append(f)
            diags.append(d)
        self._bank_u = jnp.concatenate(bank_u)          # (B, nk)
        self._bank_f = jnp.concatenate(bank_f)          # (B, kf, 2)
        d = np.asarray(jnp.concatenate(diags, axis=1))  # (R, T, 4)
        if not np.all(np.isfinite(d)):
            raise FloatingPointError("calibration blew up: lower dt or forcing_std")

        self.calibration = dict(
            p_ref=float(d[..., 0].mean()), eps_ref=float(d[..., 2].mean()),
            e_ref=float(d[..., 3].mean()), u_ref=float(np.sqrt(2 * d[..., 3].mean())),
            p_std=float(d[..., 0].std()),
            max_cfl=float(jnp.max(jax.vmap(lambda v: S.cfl(v, g))(self._bank_u))),
        )
        for name in ("p_ref", "eps_ref", "e_ref", "u_ref"):
            if c[name] is not None:
                self.calibration[name] = float(c[name])
        self._u_ref = self.calibration["u_ref"]
        self._ref = {"drag": self.calibration["p_ref"],
                     "dissipation": self.calibration["eps_ref"],
                     "energy": self.calibration["e_ref"]}[c["reward_mode"]]
        self._ref_idx = {"drag": 0, "dissipation": 2, "energy": 3}[c["reward_mode"]]

    # ------------------------------------------------------------------
    # disco_rl single-stream interface
    # ------------------------------------------------------------------
    def initial_state(self, rng):
        i = jax.random.randint(rng, (), 0, self._bank_u.shape[0])
        return self._make_state(self._bank_u[i], self._bank_f[i])

    def episode_reset(self, rng, state):
        del state
        return self.initial_state(rng)

    def step(self, rng, state, action):
        signs = self._actions[action]
        u_hat, d = self._advance(state["u_hat"], state["f"], signs)
        cost = self.cfg["actuation_cost"] * jnp.sum(signs**2)
        metric = d[self._ref_idx]
        if self.cfg["reward_mode"] == "drag":
            # Net power: energy the actuators *put in* is paid for, energy they
            # extract is not credited (a jet can't act as a generator). This
            # stops the agent driving u against f to make P_in negative.
            metric = metric + jnp.maximum(d[1], 0.0)
        r = -(metric - self._ref) / self._ref - cost
        return dict(u_hat=u_hat, f=self._ou_update(rng, state["f"]),
                    t=state["t"] + 1, reward=r.astype(jnp.float32),
                    diag=d.astype(jnp.float32))

    def is_terminal(self, state):
        return state["t"] >= self.cfg["episode_len"]

    def render(self, state):
        u = S.to_physical(state["u_hat"], self.grid) / self._u_ref
        if self.cfg["obs_mode"] == "full":
            return u.astype(jnp.float32)
        return u[self._sensor_idx].astype(jnp.float32)

    def reward(self, state):
        return state["reward"]

    # ------------------------------------------------------------------
    # extras (not used by disco_rl; for analysis / logging)
    # ------------------------------------------------------------------
    def field(self, state):
        return S.to_physical(state["u_hat"], self.grid)

    def spectra(self, state):
        """Returns (k, E(k), T(k), Pi(k)) for the current state."""
        g = self.grid
        u = state["u_hat"]
        return g.k, S.energy_spectrum(u, g), S.transfer_spectrum(u, g), S.energy_flux(u, g)

    def diagnostics(self, state):
        """Means over the last control interval: P_in, P_act, eps, E."""
        return dict(zip(("P_in", "P_act", "eps", "E"), state["diag"]))


# ----------------------------------------------------------------------
# disco_rl glue
# ----------------------------------------------------------------------

def get_config_burgers(**overrides):
    """ml_collections ConfigDict of settings, in the style of get_config_catch()."""
    from ml_collections import config_dict
    cfg = {k: v for k, v in DEFAULTS.items() if v is not None}
    cfg.update(overrides)
    return config_dict.ConfigDict(cfg)


def make_disco_env(batch_size: int, env_settings=None):
    """Batched, jittable DiscoRL environment (requires the disco_rl package)."""
    from disco_rl.environments.wrappers import batched_jittable_env
    settings = env_settings if env_settings is not None else get_config_burgers()
    return batched_jittable_env.BatchedJittableEnvironment(BurgersAFC, batch_size, settings)
