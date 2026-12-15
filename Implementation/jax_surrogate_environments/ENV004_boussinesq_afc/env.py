"""Boussinesq (Peregrine) flow-over-topography active-flow-control environment for DiscoRL.

A current U flows over a submerged obstacle on the bed, in the obstacle's frame:

    eta_t + [(h + eta) u]_x = q
    u_t + u u_x + eta_x = B (u_t + U0 u_x) - p_x - q+ u / (h + eta)
    B v = h/2 (h v)_xx - h^2/6 v_xx

with h(x) = 1 - b(x) (units g = h0 = 1, so U is the Froude number F). The
obstacle b(x) can be any smooth submerged shape (see `topography`).

Why this is a wake-control surrogate
------------------------------------
  * The obstacle is the bluff body and its drag is a real pressure (form) drag:
    the wave resistance D = int (eta + p) b_x dx.
  * In the transcritical band (roughly 1 - sqrt(3b/2) < F < 1 + sqrt(3b/2)) the
    obstacle sheds solitary waves upstream periodically: a self-sustained
    nonlinear "shedding" regime between two steady regimes.
  * The dispersive term makes the momentum equation elliptic in u_t, the
    analogue of the pressure-Poisson coupling in incompressible flow.
  * A hidden Ornstein-Uhlenbeck fluctuation of the inflow speed (gusts /
    free-stream unsteadiness) moves the flow around inside that band.
  * Actuators are bed blowing/suction slots on the obstacle (zero-net-mass-flux,
    the analogue of synthetic jets) or surface-pressure patches; sensors are
    wave gauges or depth-averaged velocity probes.

Reward modes
------------
All have the form r = -(metric - ref) / ref - lambda * (#active actuators),
with ref the uncontrolled mean (r ~ 0 with no control).
    'power'   metric = D U + max(P_act, 0)  drag power plus actuator power put in;
              power the actuators extract is not credited (default)
    'drag'    metric = D
    'energy'  metric = wave energy relative to the uniform stream

Interface
---------
`BoussinesqAFC` follows the single-stream interface of disco_rl's jittable envs
(disco_rl/environments/jittable_envs.py: _SingleStreamCatch):
    num_actions, initial_state(rng), episode_reset(rng, state),
    step(rng, state, action), is_terminal(state), render(state), reward(state)
so it plugs into `BatchedJittableEnvironment` (see `make_disco_env`).
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import solver as S

DEFAULTS: dict[str, Any] = dict(
    # --- numerics ---
    n=256,                  # grid points (2/3 dealiasing -> 85 active modes)
    length=128.0,           # domain length, in still-water depths
    dt=0.2,                 # RK4 step (statistics converged, see validate.py)
    substeps=5,             # RK4 steps per agent action -> control dt = 1.0
    sponge_width=0.25,      # each absorbing layer, as a fraction of the length
    sponge_strength=0.2,    # relaxation rate at the domain ends (gentle layers reflect least)
    friction=0.0,           # quadratic bed friction cf (0 = inviscid)
    # --- flow ---
    froude=1.0,             # mean inflow speed U0 = F (units of sqrt(g h0)); band ~0.73-1.27 at the defaults
    inflow_noise=0.03,      # stationary std of the OU inflow fluctuation (hidden)
    inflow_tau=25.0,        # its correlation time
    # --- topography ---
    topography="gaussian",  # 'gaussian' | 'double' | 'ridge' | 'random' | 'custom'
    bump_height=0.05,       # peak height (fraction of depth); keep F-dependent waves weakly nonlinear
    bump_width=4.0,         # Gaussian std / ridge half-length (depths); >~ 2 for Boussinesq validity
    bump_center=0.5,        # obstacle centre, as a fraction of the length
    bump_spacing=16.0,      # 'double': distance between the two bumps
    topo_seed=0,            # 'random': seed of the random seabed
    bathymetry=None,        # 'custom': callable b(x) or array of length n
    # --- actuators ---
    actuator_type="pressure",  # 'pressure' (surface patches) | 'mass' (bed blowing/suction; see README)
    n_actuators=4,
    actuator_offsets=None,  # positions relative to the obstacle centre; default spans +-1.5 bump_width
    actuator_width=1.0,     # Gaussian width (depths)
    actuator_amp=0.02,      # peak pressure head (or, for mass, volume flux per length)
    action_mode="joint",    # 'joint': 3**n_act sign patterns; 'single': 2*n_act+1
    # --- sensors / observation ---
    n_sensors=8,
    sensor_span=32.0,       # uniform sensors cover centre +- span
    sensor_positions=None,  # explicit positions in [0, L) (overrides n_sensors / span)
    sensor_field="eta",     # 'eta' (wave gauges) | 'u' (velocity probes) | 'both'
    sensor_noise=0.0,       # Gaussian noise std, in units of the uncontrolled rms
    obs_history=1,          # sensor frames stacked into one observation (newest first)
    obs_stride=1,           # control steps between stacked frames
    obs_last_action=False,  # append the previous actuator signs
    obs_mode="sensors",     # 'sensors' | 'full' (eta and u everywhere, for ablations)
    # --- reward ---
    reward_mode="power",    # 'power' | 'drag' | 'energy'
    actuation_cost=0.01,    # lambda, per active actuator, in units of the reference
    # --- episodes ---
    episode_len=300,        # agent steps (= 300 time units ~ 3-4 soliton emission periods)
    # --- initial-state bank & calibration (run once in __init__) ---
    bank_runs=32,           # independent uncontrolled runs (vmapped)
    bank_per_run=16,        # snapshots per run -> bank of 512 states
    spinup_time=600.0,      # long enough for the upstream soliton train to reach the sponge
    snapshot_every=25.0,
    seed=0,
    # Supply these to skip calibration (the bank is still generated).
    p_ref=None, d_ref=None, e_ref=None, eta_ref=None, u_ref=None,
)

_DIAG = ("D", "P_act", "P_drag", "E_w", "U")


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
    d = (x[None, :] - np.asarray(centres)[:, None] + length / 2) % length - length / 2
    return np.exp(-0.5 * (d / width) ** 2)


def make_topography(x: np.ndarray, c: dict) -> np.ndarray:
    """Obstacle height b(x) for the settings c, tapered to zero inside the sponges."""
    L, x0 = c["length"], c["bump_center"] * c["length"]
    H, W = c["bump_height"], c["bump_width"]
    kind = c["topography"]
    if kind == "gaussian":
        b = H * _periodic_gaussians(x, [x0], W, L)[0]
    elif kind == "double":
        s = c["bump_spacing"] / 2
        b = H * _periodic_gaussians(x, [x0 - s, x0 + s], W, L).sum(0)
    elif kind == "ridge":
        edge = 1.5                                   # smoothness of the flanks (depths)
        b = 0.5 * H * (np.tanh((x - x0 + W) / edge) - np.tanh((x - x0 - W) / edge))
    elif kind == "random":
        rng = np.random.default_rng(c["topo_seed"])
        m = 6
        cen = x0 + rng.uniform(-4 * W, 4 * W, m)
        wid = rng.uniform(0.5 * W, 1.5 * W, m)
        amp = rng.uniform(-1.0, 1.0, m)
        b = sum(a * _periodic_gaussians(x, [ci], wi, L)[0] for a, ci, wi in zip(amp, cen, wid))
        b = H * b / np.abs(b).max()
    elif kind == "custom":
        bath = c["bathymetry"]
        if bath is None:
            raise ValueError("topography='custom' needs bathymetry=callable or array")
        b = np.asarray(bath(x) if callable(bath) else bath, dtype=np.float64)
        if b.shape != x.shape:
            raise ValueError(f"bathymetry has shape {b.shape}, expected {x.shape}")
    else:
        raise ValueError(f"unknown topography {kind!r}")
    # The sponges assume a flat bed; taper anything that reaches them.
    taper = 1.0 - S.sponge_profile(x, L, c["sponge_width"] * L * 1.1, 1.0)
    return b * taper


class BoussinesqAFC:
    """Single-stream Boussinesq flow-over-topography control environment (jittable)."""

    def __init__(self, **settings):
        unknown = set(settings) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        c = {**DEFAULTS, **settings}
        assert c["reward_mode"] in ("power", "drag", "energy")
        assert c["obs_mode"] in ("sensors", "full")
        assert c["sensor_field"] in ("eta", "u", "both")
        assert c["actuator_type"] in ("mass", "pressure")
        assert c["obs_history"] >= 1 and c["obs_stride"] >= 1
        self._buf_len = (c["obs_history"] - 1) * c["obs_stride"] + 1
        self.cfg = c
        L, n = float(c["length"]), int(c["n"])
        x = L * np.arange(n) / n
        self.x0 = c["bump_center"] * L
        b = make_topography(x, c)
        g = S.make_grid(n, L, c["dt"], b, c["sponge_width"] * L, c["sponge_strength"],
                        c["friction"], frame_speed=c["froude"])
        self.grid = g
        self._ctrl_dt = c["dt"] * c["substeps"]
        k = S.wavenumbers(n, L)
        w = np.where((np.arange(n // 2 + 1) == 0) | (np.arange(n // 2 + 1) == n // 2), 1.0, 2.0)

        # Inflow fluctuation: OU process, updated once per control step.
        self._rho = math.exp(-self._ctrl_dt / c["inflow_tau"])
        self._ou_noise = c["inflow_noise"] * math.sqrt(1.0 - self._rho**2)

        # Actuators: zero-mean periodic Gaussian bumps (peak 1).
        na = c["n_actuators"]
        offs = (np.linspace(-1.5, 1.5, na) * c["bump_width"] if c["actuator_offsets"] is None
                else np.asarray(c["actuator_offsets"], dtype=np.float64))
        if offs.size != na:
            raise ValueError("actuator_offsets must have n_actuators entries")
        xa = (self.x0 + offs) % L
        bumps = _periodic_gaussians(x, xa, c["actuator_width"], L)
        bumps -= bumps.mean(axis=1, keepdims=True)       # zero net mass / zero net force
        bumps /= np.abs(bumps).max(axis=1, keepdims=True)
        mask = np.asarray(g.mask, dtype=np.float64)
        bumps = np.fft.irfft(np.fft.rfft(bumps, axis=1) * mask, n=n, axis=1)
        self._act_shapes = jnp.asarray(bumps, jnp.float32)          # (na, n)
        self.actuator_positions = xa
        self._actions = jnp.asarray(_action_table(na, c["action_mode"]), jnp.float32)

        # Sensors: point values from the Fourier series (any position in [0, L)).
        if c["sensor_positions"] is not None:
            xs = np.asarray(c["sensor_positions"], dtype=np.float64) % L
        else:
            m = c["n_sensors"]
            xs = self.x0 + c["sensor_span"] * (2 * (np.arange(m) + 0.5) / m - 1)
        self.sensor_positions = xs
        phi = w[None, :] * np.exp(1j * k[None, :] * xs[:, None]) / n   # f(xs) = Re(phi @ rfft f)
        self._phi = jnp.asarray(phi, jnp.complex64)
        self._fields = {"eta": (0,), "u": (1,), "both": (0, 1)}[c["sensor_field"]]

        self._scale = jnp.ones(2, jnp.float32)  # temporary until calibration
        self._build_bank_and_calibrate()

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def num_actions(self) -> int:
        return int(self._actions.shape[0])

    @property
    def obs_size(self) -> int:
        c = self.cfg
        frame = 2 * c["n"] if c["obs_mode"] == "full" else len(self._fields) * len(self.sensor_positions)
        return frame * c["obs_history"] + (c["n_actuators"] if c["obs_last_action"] else 0)

    @property
    def topography(self) -> np.ndarray:
        return np.asarray(self.grid.b)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _act_fields(self, signs):
        f = (signs * self.cfg["actuator_amp"]) @ self._act_shapes
        z = jnp.zeros_like(f)
        return (f, z) if self.cfg["actuator_type"] == "mass" else (z, f)   # (q, p)

    def _diag(self, s, U, q, p):
        g = self.grid
        D = S.drag(s, q, p, g)
        return jnp.stack([D, S.actuator_power(s, U, q, p, g), D * U,
                          S.wave_energy(s, U, g), U * jnp.ones(())])

    def _advance(self, s, dU, signs):
        """Integrates one control interval. Returns the new state and the time-mean
        diagnostics [D, P_act, P_drag, E_w, U] over the interval."""
        g = self.grid
        U = self.cfg["froude"] + dU
        q, p = self._act_fields(signs)

        def body(v, _):
            return S.rk4_step(v, U, q, p, g), self._diag(v, U, q, p)

        d_start = self._diag(s, U, q, p)
        s, diags = jax.lax.scan(body, s, None, length=self.cfg["substeps"])
        mean = (diags.sum(axis=0) - 0.5 * d_start + 0.5 * self._diag(s, U, q, p)) / self.cfg["substeps"]
        return s, mean

    def _ou_update(self, rng, dU):
        return self._rho * dU + self._ou_noise * jax.random.normal(rng, ())

    def _metric(self, d):
        mode = self.cfg["reward_mode"]
        if mode == "power":
            # Actuator power put in is paid for; power extracted is not credited.
            return d[2] + jnp.maximum(d[1], 0.0)
        return d[{"drag": 0, "energy": 3}[mode]]

    def _reward(self, d, signs):
        cost = self.cfg["actuation_cost"] * jnp.sum(signs**2)
        return -(self._metric(d) - self._ref) / self._ref - cost

    def _sense(self, s):
        """Noise-free sensor readings, (n_fields * n_sensors,), unnormalised (u minus U0)."""
        vals = []
        for f in self._fields:
            v = jnp.real(self._phi @ jnp.fft.rfft(s[f]))
            vals.append(v - self.cfg["froude"] if f == 1 else v)
        return jnp.concatenate(vals)

    def _frame(self, rng, s):
        c = self.cfg
        if c["obs_mode"] == "full":
            clean = jnp.concatenate([s[0] / self._scale[0], (s[1] - c["froude"]) / self._scale[1]])
        else:
            scale = jnp.repeat(self._scale[jnp.asarray(self._fields)], len(self.sensor_positions))
            clean = self._sense(s) / scale
        noise = c["sensor_noise"] * jax.random.normal(rng, clean.shape)
        return (clean + noise).astype(jnp.float32)

    def _make_state(self, rng, s, dU):
        frame = self._frame(rng, s)
        return dict(s=s.astype(jnp.float32), dU=jnp.asarray(dU, jnp.float32),
                    obs=jnp.tile(frame[None], (self._buf_len, 1)),
                    last_signs=jnp.zeros(self.cfg["n_actuators"], jnp.float32),
                    t=jnp.zeros((), jnp.int32), reward=jnp.zeros((), jnp.float32),
                    diag=jnp.zeros(len(_DIAG), jnp.float32))

    def _build_bank_and_calibrate(self):
        c, g = self.cfg, self.grid
        R = c["bank_runs"]
        key = jax.random.PRNGKey(c["seed"])
        k_u, key = jax.random.split(key)
        dU0 = c["inflow_noise"] * jax.random.normal(k_u, (R,))
        s0 = jax.vmap(lambda d: S.uniform_stream(c["froude"] + d, g))(dU0)
        zero = jnp.zeros(c["n_actuators"])

        def run(s, dU, rng, n_steps):
            def ctrl_step(carry, r):
                s, dU = carry
                s, d = self._advance(s, dU, zero)
                return (s, self._ou_update(r, dU)), d
            (s, dU), d = jax.lax.scan(ctrl_step, (s, dU), jax.random.split(rng, n_steps))
            return s, dU, d

        n_spin = int(round(c["spinup_time"] / self._ctrl_dt))
        n_snap = int(round(c["snapshot_every"] / self._ctrl_dt))
        run_spin = jax.jit(jax.vmap(lambda s, d, r: run(s, d, r, n_spin)))
        run_snap = jax.jit(jax.vmap(lambda s, d, r: run(s, d, r, n_snap)))

        s, dU, _ = run_spin(s0, dU0, jax.random.split(key, R))
        bank_s, bank_dU, diags = [], [], []
        for _ in range(c["bank_per_run"]):
            key, sub = jax.random.split(key)
            s, dU, d = run_snap(s, dU, jax.random.split(sub, R))
            bank_s.append(s)
            bank_dU.append(dU)
            diags.append(d)
        self._bank_s = jnp.concatenate(bank_s)          # (B, 2, n)
        self._bank_dU = jnp.concatenate(bank_dU)        # (B,)
        d = np.asarray(jnp.concatenate(diags, axis=1))  # (R, T, 5)
        if not np.all(np.isfinite(d)):
            raise FloatingPointError("calibration blew up: lower dt or bump_height")

        # Sensor normalisation: rms of eta and of (u - U0) at the sensors, over the bank.
        bank = np.asarray(self._bank_s)
        phi = np.asarray(self._phi)
        eta_s = np.real(np.fft.rfft(bank[:, 0]) @ phi.T)
        u_s = np.real(np.fft.rfft(bank[:, 1]) @ phi.T) - c["froude"]
        self.calibration = dict(
            p_ref=float(d[..., 2].mean()), d_ref=float(d[..., 0].mean()),
            e_ref=float(d[..., 3].mean()),
            eta_ref=float(np.sqrt(np.mean(eta_s**2))), u_ref=float(np.sqrt(np.mean(u_s**2))),
            d_std=float(d[..., 0].std()),
            max_eta=float(np.abs(bank[:, 0]).max()),
            max_cfl=float(jnp.max(jax.vmap(lambda v: S.cfl(v, g))(self._bank_s))),
        )
        for name in ("p_ref", "d_ref", "e_ref", "eta_ref", "u_ref"):
            if c[name] is not None:
                self.calibration[name] = float(c[name])
        cal = self.calibration
        b_max = float(np.abs(np.asarray(g.b)).max())
        if cal["d_ref"] <= 0.05 * b_max**1.5 and c["reward_mode"] != "energy":
            raise ValueError(
                f"uncontrolled drag is ~0 (D_ref={cal['d_ref']:.2e}): F={c['froude']} is outside the "
                "transcritical band for this obstacle, so 'power'/'drag' rewards are undefined. "
                "Lower the Froude number, raise bump_height, or use reward_mode='energy'.")
        self._scale = jnp.asarray([cal["eta_ref"], cal["u_ref"]], jnp.float32)
        self._ref = {"power": cal["p_ref"], "drag": cal["d_ref"], "energy": cal["e_ref"]}[c["reward_mode"]]

    # ------------------------------------------------------------------
    # disco_rl single-stream interface
    # ------------------------------------------------------------------
    def initial_state(self, rng):
        k_i, k_o = jax.random.split(rng)
        i = jax.random.randint(k_i, (), 0, self._bank_s.shape[0])
        return self._make_state(k_o, self._bank_s[i], self._bank_dU[i])

    def episode_reset(self, rng, state):
        del state
        return self.initial_state(rng)

    def step(self, rng, state, action):
        k_ou, k_obs = jax.random.split(rng)
        signs = self._actions[action]
        s, d = self._advance(state["s"], state["dU"], signs)
        frame = self._frame(k_obs, s)
        obs = jnp.concatenate([frame[None], state["obs"][:-1]], axis=0)
        return dict(s=s, dU=self._ou_update(k_ou, state["dU"]), obs=obs,
                    last_signs=signs.astype(jnp.float32), t=state["t"] + 1,
                    reward=self._reward(d, signs).astype(jnp.float32),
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
        """(eta, u) on the grid."""
        return state["s"][0], state["s"][1]

    def sensors_clean(self, state):
        """Noise-free sensor readings (unnormalised; velocity minus U0)."""
        return self._sense(state["s"])

    def diagnostics(self, state):
        """Means over the last control interval: D, P_act, P_drag = D U, E_w, U."""
        return dict(zip(_DIAG, state["diag"]))


# ----------------------------------------------------------------------
# disco_rl glue
# ----------------------------------------------------------------------

def get_config_boussinesq(**overrides):
    """ml_collections ConfigDict of settings, in the style of get_config_catch()."""
    from ml_collections import config_dict
    cfg = {k: v for k, v in DEFAULTS.items() if v is not None}
    cfg.update(overrides)
    return config_dict.ConfigDict(cfg)


def make_disco_env(batch_size: int, env_settings=None):
    """Batched, jittable DiscoRL environment (requires the disco_rl package)."""
    from disco_rl.environments.wrappers import batched_jittable_env
    settings = env_settings if env_settings is not None else get_config_boussinesq()
    return batched_jittable_env.BatchedJittableEnvironment(BoussinesqAFC, batch_size, settings)
