# ENV003_ks_afc: a Kuramoto–Sivashinsky flow-control environment for DiscoRL

A cheap, jittable, **chaotic** surrogate for flow control, built to sit in a
DiscoRL meta-training set next to `ENV001_langevin_wake` and
`ENV002_burgers_afc`. ENV002 is driven by a hidden external disturbance. Here
nothing forces the flow: large scales are linearly unstable, the nonlinearity
carries their energy to small scales, and hyperdiffusion removes it. The
result is self-sustained deterministic chaos with a positive Lyapunov
exponent. The agent sees a few (optionally noisy, optionally gradient) point
sensors and drives a few localised actuators.

**Start with `ks_afc_tutorial.ipynb`.** It walks through the interface,
checks the physics against theory, measures chaos and the energy budget,
quantifies partial observability, compares baselines and reward modes across a
family of variants, and shows how to plug the environment into DiscoRL or a
JAX training loop. Its figures are saved in `tutorial_images/`.

```
ENV003_ks_afc/
  ks_afc_tutorial.ipynb  worked tutorial (figures in tutorial_images/)
  solver.py     pseudo-spectral KS on [0, L): 2/3 dealiasing, ETDRK4, budget terms,
                E(k), T(k), Pi(k), translation-invariant distance, Newton equilibria
  env.py        KSAFC: disco_rl single-stream interface + make_disco_env()
  baselines.py  off / random / opposition / greedy / mpc controllers, batched rollout
  validate.py   12 checks + validation.png
```

## Quick start

```python
import sys
sys.path.append("Implementation/jax_surrogate_environments")   # from the repo root
sys.path.append("path/to/disco_rl")                            # google-deepmind/disco_rl
from ENV003_ks_afc import make_disco_env, get_config_ks

cfg = get_config_ks(n_sensors=4, sensor_noise=0.1, obs_history=4, obs_stride=2)
env = make_disco_env(batch_size=64, env_settings=cfg)
state, ts = env.reset(jax.random.PRNGKey(0))
state, ts = env.step(state, actions)                     # actions: int32 (64,)
```

`KSAFC` exposes the same methods as disco_rl's `_SingleStreamCatch` and
`BurgersAFC` (`num_actions`, `initial_state`, `episode_reset`, `step`,
`is_terminal`, `render`, `reward`). So `BatchedJittableEnvironment` wraps it
directly, and the same baselines/rollout helpers and functional adapter work
for both PDE environments. Run the checks with:

```
# from the repo root
PYTHONPATH=Implementation/jax_surrogate_environments:path/to/disco_rl \
    python -m ENV003_ks_afc.validate Implementation/jax_surrogate_environments/ENV003_ks_afc/validation.png
```

Dependencies: `jax`, `numpy`, `scipy` (Newton solve for the equilibria). Add
`matplotlib` for figures, `optax` for the tutorial's decoder study, and
`disco_rl` (with its deps) for the wrapper.

## The physics

$$u_t + u u_x + u_{xx} + u_{xxxx} = a(x,t), \qquad x\in[0,L)\ \text{periodic}$$

- **Instability, transfer, dissipation.** Fourier modes grow at
  $\sigma(k)=k^2-k^4$, so only $0<k<1$ is unstable. $uu_x$ moves energy
  between scales and conserves it exactly.
- **Domain length $L$** plays the role of the Reynolds number, with about
  $L/2\pi$ unstable modes. $L=22$ (default) is weakly chaotic: 3 unstable
  modes, $\lambda_1\approx0.047$, Lyapunov time ≈ 21 time units.
- **Actuators.** `n_actuators` zero-mean Gaussian bumps (width 0.4). Each one
  is off, +A or −A: `action_mode="joint"` gives $3^4=81$ discrete actions,
  and `"single"` gives $2n+1$.
- **Energy budget.** With spatial means:
  $\dot E = P_{\rm prod} - D + P_{\rm act}$, where
  $P_{\rm prod}=\langle u_x^2\rangle$, $D=\langle u_{xx}^2\rangle$ and
  $P_{\rm act}=\langle au\rangle$.

### Reward

All modes have the form $r = -(m - m_{\rm ref})/m_{\rm ref} - \lambda\,\#\text{active}$,
with $m_{\rm ref}$ the uncontrolled mean. So $r\approx0$ with no control, and
$r\to1$ if the metric is driven to zero.

| `reward_mode` | metric $m$ |
|---|---|
| `power` (default) | $D + \max(P_{\rm act},0)$: net dissipated power. Actuator input is charged, extraction isn't credited |
| `dissipation` | $D$ |
| `energy` | $E$ |
| `target` | squared distance to the **translation orbit** of equilibrium `target_eq` (E1, E2, E3 at $L=22$), as in Bucci et al. (2019) |

## Partial observability (sensor settings)

| setting | effect |
|---|---|
| `n_sensors`, `sensor_layout` (`uniform` + `sensor_offset`, or `random` + `sensor_seed`), `sensor_positions` | where the sensors are. Readings come from the Fourier series, so positions are arbitrary |
| `sensor_field` = `u` / `ux` / `both` | velocity, gradient (wall-shear-like), or both |
| `sensor_noise` | Gaussian noise, in units of the field's uncontrolled rms |
| `obs_history`, `obs_stride` | stack past frames (newest first), `obs_stride` control steps apart |
| `obs_last_action` | append the previous actuator signs |
| `obs_mode="full"` | observe the whole field (ablation) |

How much of the state the sensors reveal (R² of the full field decoded from
the observation, held-out uncontrolled flows; tutorial §6):

| observation | linear decoder | MLP decoder |
|---|---|---|
| 2 sensors | 0.30 | 0.50 |
| 4 sensors | 0.57 | 0.84 |
| 8 sensors (default) | 0.88 | 0.99 |
| 4 sensors, `u` and `u_x` | 0.91 | 1.00 |
| 4 sensors, noise 0.3 | 0.52 | 0.72 |
| 4 sensors, history 8×2 | 0.57 | 0.97 |

Two points: the state is a *nonlinear* function of the readings, and history
only helps a nonlinear decoder. With few sensors, memory is what recovers the
hidden part of the state.

## Baselines

Defaults, `power` reward, same flows for every policy:

| controller | reward/step | dissipation change |
|---|---|---|
| random | −0.13 | +6 % |
| off | 0.00 | 0 % |
| greedy (full state, 1-step lookahead) | +0.35 | −35 % |
| opposition (sensor-only, reactive) | +0.39 | −43 % |
| mpc (full state, action held 8 steps) | +0.59 | −60 % |

Rankings change across variants (tutorial §8; opposition / mpc):
- **4 sensors** (not co-located with the actuators): opposition collapses to
  −1.29, while mpc stays at +0.58.
- **L = 36:** nothing beats doing nothing (−0.29 / −0.19).
- **Weak actuators:** opposition beats mpc (+0.40 / +0.34).
- **target E2:** opposition scores +0.88, because it locks the flow into E2,
  while mpc drops to −0.20.

The greedy–mpc gap is a credit-assignment gap, and no single controller wins
everywhere, which is the diversity meta-training needs. **mpc is a reference,
not an upper bound.**

## Calibration and initial states

On construction (~2 s on CPU) the env runs 64 uncontrolled simulations for 200
time units. From these it stores a bank of 512 chaotic states for resets
(snapshots 25 time units apart, more than one Lyapunov time) and computes
`d_ref`, `p_ref`, `e_ref`, `u_ref`, `ux_ref` (and `dist_ref` in target mode),
available as `env.calibration`. Pass any of them as settings to fix them
across runs. The equilibria (`env.equilibria`) are computed by Newton's method
in the antisymmetric subspace, on first use.

## Settings worth varying for a diverse meta-training set

| knob | effect |
|---|---|
| `length` (+ `n`) | chaos level / number of unstable modes. Keep $2\pi(n/3)/L \gtrsim 3$ (e.g. L=36 → n=96, L=50 → n=128) |
| `n_actuators`, `actuator_width`, `actuator_amp` | control authority |
| sensor settings above | degree of partial observability |
| `reward_mode`, `target_eq`, `actuation_cost` | the goal |
| `substeps` | control interval relative to the Lyapunov time |
| `episode_len` | horizon (400 steps = 100 time units ≈ 5 Lyapunov times) |

## Validation (all pass)

1. Linear growth rates match $k^2-k^4$ to 1e-6.
2. ETDRK4 converges in dt with local order 3.2 → 3.6 → (4) in float64. This
   is the known mild order reduction of Cox–Matthews on stiff problems; the
   error at dt = 0.05 is 2e-7.
3. Detailed transfer conservation: $|\sum T(k)|/\max|T| \approx 2\times10^{-7}$.
4. Energy budget under control closes to 4e-4 (the trapezoid-rule averages of
   the diagnostics set this residual).
5. Zero-mean actuation conserves $\langle u\rangle$ (3e-8).
6. Uncontrolled $\langle P_{\rm prod}\rangle = \langle D\rangle$; all calibration runs chaotic.
7. Equilibria E1–E3 at L = 22 match the energies of Cvitanović et al. (2010):
   0.2609, 0.4382, 1.5876.
8. Leading Lyapunov exponent 0.047 ± 0.001 (literature ≈ 0.043–0.048).
9. ⟨D⟩, ⟨E⟩ change < 1 % at dt/2 and at n = 128.
10. Spectral sensors reproduce the field at grid points (2e-7).
11. Baselines ordered random < off < greedy < opposition < mpc.
12. Runs through disco_rl's `BatchedJittableEnvironment`. Throughput:
    ~150k agent steps/s at batch 32 and ~200k at batch 256, on 2 CPU cores.

## Limitations

KS is 1D and scalar, with no pressure, incompressibility or vortex stretching.
Its spectrum decays exponentially, with no inertial range. The "drag" is
energetic (dissipated power), not a force. There's no external disturbance:
all unpredictability comes from chaos, and sensor noise is the only stochastic
element. Treat it as the environment in the set that covers **intrinsic
instability and chaos**, not a substitute for Navier–Stokes.
