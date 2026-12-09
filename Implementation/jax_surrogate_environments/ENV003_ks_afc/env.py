"""Kuramoto-Sivashinsky active-flow-control environment for DiscoRL.

A cheap, chaotic surrogate for flow control:

    u_t + u u_x + u_xx + u_xxxx = a(x, t),    x in [0, L), periodic.

Unlike ENV002 (Burgers), nothing drives the flow from outside. The +u_xx term
makes large scales unstable (production), u u_x moves energy between scales,
and +u_xxxx removes it at small scales (dissipation). The result is
self-sustained spatiotemporal chaos whose complexity is set by L (about L/2pi
unstable modes; L = 22 is the standard benchmark). The agent sees a few noisy
point sensors and drives a few localised actuators.

Energy budget (spatial means):   dE/dt = P_prod - D + P_act
    P_prod = <u_x^2>,  D = <u_xx^2>,  P_act = <a u>,  E = 1/2 <u^2>.

Reward modes
------------
All modes have the form r = -(metric - ref) / ref - lambda * (#active actuators),
with ref the uncontrolled mean, so r ~ 0 with no control and r -> 1 if the
metric is driven to zero.
    'power'        metric = D + max(P_act, 0)   (net dissipated power; default)
    'dissipation'  metric = D
    'energy'       metric = E
    'target'       metric = squared distance to the translation orbit of an
                   equilibrium (E1, E2, E3 at L = 22), as in Bucci et al. (2019)

Partial observability
---------------------
    sensor_layout      'uniform' (with sensor_offset) | 'random' (fixed by
                       sensor_seed); or give sensor_positions explicitly
    sensor_field       'u' | 'ux' (wall-shear-like gradient) | 'both'
    sensor_noise       Gaussian noise std, in units of the uncontrolled rms
    obs_history        number of past sensor frames stacked (newest first)
    obs_stride         control steps between stacked frames
    obs_last_action    append the previous actuator signs to the observation
    obs_mode           'sensors' | 'full' (whole field, for ablations)
Sensors are evaluated from the Fourier series, so they need not sit on grid
points.

Interface
---------
`KSAFC` follows the single-stream interface of disco_rl's jittable envs
(disco_rl/environments/jittable_envs.py: _SingleStreamCatch):
    num_actions, initial_state(rng), episode_reset(rng, state),
    step(rng, state, action), is_terminal(state), render(state), reward(state)
so it plugs into `BatchedJittableEnvironment` (see `make_disco_env`).
"""

from __future__ import annotations

import itertools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import solver as S

DEFAULTS: dict[str, Any] = dict(
    # --- numerics ---
    n=64,                   # grid points (2/3 dealiasing -> 21 active modes)
    length=22.0,            # domain length L: the "Reynolds number" (~L/2pi unstable modes)
    dt=0.05,                # solver step (ETDRK4; statistics converged, see validate.py)
    substeps=5,             # solver steps per agent action -> control dt = 0.25
    # --- actuators ---
    n_actuators=4,
    actuator_width=0.4,     # Gaussian width (same units as L)
    actuator_amp=1.0,       # peak forcing per actuator (u_rms ~ 1.2 at L = 22)
    actuator_offset=0.5,    # actuator i at (i + offset) * L / n_actuators
    action_mode="joint",    # 'joint': 3**n_act sign patterns; 'single': 2*n_act+1
    # --- sensors / observation (partial observability) ---
    n_sensors=8,
    sensor_layout="uniform",  # 'uniform' | 'random'
    sensor_offset=0.0,      # uniform: sensor j at (j + offset) * L / n_sensors
    sensor_seed=0,          # random layout: positions fixed at construction
    sensor_positions=None,  # explicit positions (overrides layout and n_sensors)
    sensor_field="u",       # 'u' | 'ux' | 'both'
    sensor_noise=0.0,       # noise std, in units of the uncontrolled rms of the field
    obs_history=1,          # sensor frames stacked into one observation (newest first)
    obs_stride=1,           # control steps between stacked frames (history spans (H-1)*stride steps)
    obs_last_action=False,  # append previous actuator signs
    obs_mode="sensors",     # 'sensors' (partial obs) | 'full' (whole field)
    # --- reward ---
    reward_mode="power",    # 'power' | 'dissipation' | 'energy' | 'target'
    target_eq=1,            # 'target' mode: which equilibrium (1-based, ordered by wavenumber)
    actuation_cost=0.01,    # lambda, per active actuator, in units of the reference
    # --- episodes ---
    episode_len=400,        # agent steps (= 100 time units ~ 4-5 Lyapunov times at L = 22)
    # --- initial-state bank & calibration (run once in __init__) ---
    bank_runs=64,           # independent uncontrolled runs (vmapped)
    bank_per_run=8,         # snapshots per run -> bank of 512 states
    spinup_time=200.0,      # discard the transient from the random initial condition
    snapshot_every=25.0,    # time between snapshots (> 1 Lyapunov time)
    seed=0,
    # Supply these to skip calibration (the bank is still generated).
    d_ref=None, p_ref=None, e_ref=None, dist_ref=None, u_ref=None, ux_ref=None,
)

_DIAG = ("P_prod", "P_act", "D", "E", "dist2")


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


def _periodic_gaussians(x, centres, width, length):
    d = (x[None, :] - centres[:, None] + length / 2) % length - length / 2
    return np.exp(-0.5 * (d / width) ** 2)


class KSAFC:
    """Single-stream Kuramoto-Sivashinsky flow-control environment (jittable)."""

    def __init__(self, **settings):
        unknown = set(settings) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        c = {**DEFAULTS, **settings}
        assert c["reward_mode"] in ("power", "dissipation", "energy", "target")
        assert c["obs_mode"] in ("sensors", "full")
        assert c["sensor_field"] in ("u", "ux", "both")
        assert c["sensor_layout"] in ("uniform", "random")
        assert c["obs_history"] >= 1 and c["obs_stride"] >= 1
        self._buf_len = (c["obs_history"] - 1) * c["obs_stride"] + 1
        self.cfg = c
        L, n = float(c["length"]), int(c["n"])
        g = S.make_grid(n, L, c["dt"])
        self.grid = g
        x = np.asarray(g.x, dtype=np.float64)
        k = S.wavenumbers(n, L)
        w = np.asarray(g.weight, dtype=np.float64)
        self._ctrl_dt = c["dt"] * c["substeps"]

        # Actuators: zero-mean periodic Gaussian bumps (peak 1), stored spectrally.
        na = c["n_actuators"]
        xa = L * (np.arange(na) + c["actuator_offset"]) / na
        bumps = _periodic_gaussians(x, xa, c["actuator_width"], L)
        bumps -= bumps.mean(axis=1, keepdims=True)      # keep <u> = 0
        bumps /= np.abs(bumps).max(axis=1, keepdims=True)
        self._act_hat = jnp.asarray(np.fft.rfft(bumps, axis=1) * np.asarray(g.mask),
                                    dtype=jnp.complex64)
        self.actuator_positions = xa
        self._actions = jnp.asarray(_action_table(na, c["action_mode"]), dtype=jnp.float32)

        # Sensors: point values from the Fourier series (any position in [0, L)).
        if c["sensor_positions"] is not None:
            xs = np.asarray(c["sensor_positions"], dtype=np.float64) % L
        elif c["sensor_layout"] == "uniform":
            m = c["n_sensors"]
            xs = L * (np.arange(m) + c["sensor_offset"]) / m
        else:
            xs = np.sort(np.random.default_rng(c["sensor_seed"]).uniform(0, L, c["n_sensors"]))
        self.sensor_positions = xs
        phi = w[None, :] * np.exp(1j * k[None, :] * xs[:, None]) / n      # u(xs) = Re(phi @ u_hat)
        mats = {"u": [phi], "ux": [phi * 1j * k[None, :]],
                "both": [phi, phi * 1j * k[None, :]]}[c["sensor_field"]]
        self._sense_mat = jnp.asarray(np.concatenate(mats, axis=0), dtype=jnp.complex64)
        self._n_fields = len(mats)

        self._target_hat = jnp.zeros(n // 2 + 1, jnp.complex64)
        self._equilibria = None
        if c["reward_mode"] == "target":
            eqs = self.equilibria
            if not 1 <= c["target_eq"] <= len(eqs):
                raise ValueError(f"target_eq={c['target_eq']} but {len(eqs)} equilibria found at L={L}")
            self._target_hat = jnp.asarray(eqs[c["target_eq"] - 1]["u_hat"], jnp.complex64)

        self._build_bank_and_calibrate()

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def num_actions(self) -> int:
        return int(self._actions.shape[0])

    @property
    def obs_size(self) -> int:
        frame = self.cfg["n"] if self.cfg["obs_mode"] == "full" else self._sense_mat.shape[0]
        return frame * self.cfg["obs_history"] + (self.cfg["n_actuators"] if self.cfg["obs_last_action"] else 0)

    @property
    def equilibria(self):
        """Non-trivial equilibria (antisymmetric subspace), computed on first use."""
        if self._equilibria is None:
            self._equilibria = S.find_equilibria(self.cfg["n"], self.cfg["length"])
        return self._equilibria

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _act_field_hat(self, signs):
        return (signs * self.cfg["actuator_amp"]).astype(jnp.complex64) @ self._act_hat

    def _diag(self, u_hat, fa_hat):
        g = self.grid
        dist = (S.orbit_distance2(u_hat, self._target_hat, g)
                if self.cfg["reward_mode"] == "target" else jnp.zeros(()))
        return jnp.stack([S.production(u_hat, g), S.power(fa_hat, u_hat, g),
                          S.dissipation(u_hat, g), S.energy(u_hat, g), dist])

    def _advance(self, u_hat, signs):
        """Integrates one control interval. Returns new u_hat and the time-mean
        diagnostics [P_prod, P_act, D, E, dist2] over the interval."""
        g = self.grid
        fa_hat = self._act_field_hat(signs)

        def body(u, _):
            return S.etdrk4_step(u, fa_hat, g), self._diag(u, fa_hat)

        d_start = self._diag(u_hat, fa_hat)
        u_hat, diags = jax.lax.scan(body, u_hat, None, length=self.cfg["substeps"])
        # Trapezoid rule over the interval.
        mean = (diags.sum(axis=0) - 0.5 * d_start + 0.5 * self._diag(u_hat, fa_hat)) / self.cfg["substeps"]
        return u_hat, mean

    def _metric(self, d):
        mode = self.cfg["reward_mode"]
        if mode == "power":
            # Power the actuators put in is paid for; power they extract is not
            # credited (an actuator can't act as a generator).
            return d[2] + jnp.maximum(d[1], 0.0)
        return d[{"dissipation": 2, "energy": 3, "target": 4}[mode]]

    def _reward(self, d, signs):
        cost = self.cfg["actuation_cost"] * jnp.sum(signs**2)
        return -(self._metric(d) - self._ref) / self._ref - cost

    def _frame(self, rng, u_hat):
        """One observation frame (normalised), with sensor noise."""
        if self.cfg["obs_mode"] == "full":
            clean = S.to_physical(u_hat, self.grid) / self._u_ref
        else:
            clean = jnp.real(self._sense_mat @ u_hat) / self._sense_scale
        noise = self.cfg["sensor_noise"] * jax.random.normal(rng, clean.shape)
        return (clean + noise).astype(jnp.float32)

    def _make_state(self, rng, u_hat):
        frame = self._frame(rng, u_hat)
        return dict(u_hat=u_hat.astype(jnp.complex64),
                    obs=jnp.tile(frame[None], (self._buf_len, 1)),
                    last_signs=jnp.zeros(self.cfg["n_actuators"], jnp.float32),
                    t=jnp.zeros((), jnp.int32), reward=jnp.zeros((), jnp.float32),
                    diag=jnp.zeros(len(_DIAG), jnp.float32))

    def _build_bank_and_calibrate(self):
        c, g = self.cfg, self.grid
        R = c["bank_runs"]
        key = jax.random.PRNGKey(c["seed"])
        k_u, key = jax.random.split(key)
        u0 = 0.1 * jax.random.normal(k_u, (R, c["n"]))
        u0_hat = jax.vmap(lambda u: S.to_spectral(u - u.mean(), g) * (jnp.arange(g.k.shape[0]) <= 4))(u0)
        zero = jnp.zeros(c["n_actuators"])

        def run(u, n_steps):
            def ctrl_step(u, _):
                return self._advance(u, zero)
            return jax.lax.scan(ctrl_step, u, None, length=n_steps)

        n_spin = int(round(c["spinup_time"] / self._ctrl_dt))
        n_snap = int(round(c["snapshot_every"] / self._ctrl_dt))
        run_spin = jax.jit(jax.vmap(lambda u: run(u, n_spin)))
        run_snap = jax.jit(jax.vmap(lambda u: run(u, n_snap)))

        u, _ = run_spin(u0_hat)
        bank, diags = [], []
        for _ in range(c["bank_per_run"]):
            u, d = run_snap(u)
            bank.append(u)
            diags.append(d)
        self._bank_u = jnp.concatenate(bank)            # (B, nk)
        d = np.asarray(jnp.concatenate(diags, axis=1))  # (R, T, 5)
        if not np.all(np.isfinite(d)):
            raise FloatingPointError("calibration blew up: lower dt")

        e_run_std = d[..., 3].std(axis=1)               # a run stuck at an equilibrium has ~0
        self.calibration = dict(
            d_ref=float(d[..., 2].mean()), p_ref=float(d[..., 0].mean()),
            e_ref=float(d[..., 3].mean()),
            dist_ref=float(d[..., 4].mean()) if c["reward_mode"] == "target" else float("nan"),
            u_ref=float(np.sqrt(2 * d[..., 3].mean())), ux_ref=float(np.sqrt(d[..., 0].mean())),
            d_std=float(d[..., 2].std()), frac_chaotic=float(np.mean(e_run_std > 1e-3)),
        )
        for name in ("d_ref", "p_ref", "e_ref", "dist_ref", "u_ref", "ux_ref"):
            if c[name] is not None:
                self.calibration[name] = float(c[name])
        cal = self.calibration
        self._u_ref = cal["u_ref"]
        m = len(self.sensor_positions)
        scale = {"u": [cal["u_ref"]] * m, "ux": [cal["ux_ref"]] * m,
                 "both": [cal["u_ref"]] * m + [cal["ux_ref"]] * m}[c["sensor_field"]]
        self._sense_scale = jnp.asarray(scale, jnp.float32)
        self._ref = {"power": cal["d_ref"], "dissipation": cal["d_ref"],
                     "energy": cal["e_ref"], "target": cal["dist_ref"]}[c["reward_mode"]]

    # ------------------------------------------------------------------
    # disco_rl single-stream interface
    # ------------------------------------------------------------------
    def initial_state(self, rng):
        k_i, k_o = jax.random.split(rng)
        i = jax.random.randint(k_i, (), 0, self._bank_u.shape[0])
        return self._make_state(k_o, self._bank_u[i])

    def episode_reset(self, rng, state):
        del state
        return self.initial_state(rng)

    def step(self, rng, state, action):
        signs = self._actions[action]
        u_hat, d = self._advance(state["u_hat"], signs)
        frame = self._frame(rng, u_hat)
        obs = jnp.concatenate([frame[None], state["obs"][:-1]], axis=0)
        return dict(u_hat=u_hat, obs=obs, last_signs=signs.astype(jnp.float32),
                    t=state["t"] + 1, reward=self._reward(d, signs).astype(jnp.float32),
                    diag=d.astype(jnp.float32))

    def is_terminal(self, state):
        return state["t"] >= self.cfg["episode_len"]

    def render(self, state):
        obs = state["obs"][::self.cfg["obs_stride"]].reshape(-1)
        if self.cfg["obs_last_action"]:
            obs = jnp.concatenate([obs, state["last_signs"]])
        return obs.astype(jnp.float32)

    def reward(self, state):
        return state["reward"]

    # ------------------------------------------------------------------
    # extras (not used by disco_rl; for analysis / logging)
    # ------------------------------------------------------------------
    def field(self, state):
        return S.to_physical(state["u_hat"], self.grid)

    def sensors_clean(self, state):
        """Noise-free sensor readings (unnormalised) for the current state."""
        return jnp.real(self._sense_mat @ state["u_hat"])

    def spectra(self, state):
        """Returns (k, E(k), T(k), Pi(k)) for the current state."""
        g, u = self.grid, state["u_hat"]
        return g.k, S.energy_spectrum(u, g), S.transfer_spectrum(u, g), S.energy_flux(u, g)

    def diagnostics(self, state):
        """Means over the last control interval: P_prod, P_act, D, E, dist2."""
        return dict(zip(_DIAG, state["diag"]))


# ----------------------------------------------------------------------
# disco_rl glue
# ----------------------------------------------------------------------

def get_config_ks(**overrides):
    """ml_collections ConfigDict of settings, in the style of get_config_catch()."""
    from ml_collections import config_dict
    cfg = {k: v for k, v in DEFAULTS.items() if v is not None}
    cfg.update(overrides)
    return config_dict.ConfigDict(cfg)


def make_disco_env(batch_size: int, env_settings=None):
    """Batched, jittable DiscoRL environment (requires the disco_rl package)."""
    from disco_rl.environments.wrappers import batched_jittable_env
    settings = env_settings if env_settings is not None else get_config_ks()
    return batched_jittable_env.BatchedJittableEnvironment(KSAFC, batch_size, settings)
