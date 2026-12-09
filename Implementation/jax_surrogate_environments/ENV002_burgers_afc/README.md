# ENV002_burgers_afc: a Burgers flow-control environment for DiscoRL

A cheap, jittable surrogate for wake control, built to sit in a DiscoRL
meta-training set. It keeps the parts of a turbulent wake that matter for
control: energy injected at large scales by a coherent, time-correlated
disturbance; a forward cascade to small scales; dissipation in shocks; partial
observation through a few sensors; and a few localised actuators.

**Start with `burgers_afc_tutorial.ipynb`.** It walks through the interface,
checks the physics against theory, measures the cascade, compares a family of
environment variants and the baselines, and shows how to plug the environment
into DiscoRL or a JAX training loop. Its figures are saved in `tutorial_images/`.

```
ENV002_burgers_afc/
  burgers_afc_tutorial.ipynb  worked tutorial (figures in tutorial_images/)
  solver.py     pseudo-spectral Burgers: 2/3 dealiasing, ETDRK4, E(k), T(k), Pi(k), eps
  env.py        BurgersAFC: disco_rl single-stream interface + make_disco_env()
  baselines.py  off / random / opposition / oracle controllers, batched rollout
  validate.py   8 checks + validation.png
```

## Quick start

```python
import sys
sys.path.append("Implementation/jax_surrogate_environments")   # from the repo root
sys.path.append("path/to/disco_rl")                            # google-deepmind/disco_rl
from ENV002_burgers_afc import make_disco_env, get_config_burgers

env = make_disco_env(batch_size=64, env_settings=get_config_burgers())
state, ts = env.reset(jax.random.PRNGKey(0))
state, ts = env.step(state, actions)                     # actions: int32 (64,)
```

`BurgersAFC` exposes the same methods as disco_rl's `_SingleStreamCatch`
(`num_actions`, `initial_state`, `episode_reset`, `step`, `is_terminal`,
`render`, `reward`). That means `BatchedJittableEnvironment` wraps it directly,
and it can sit next to Catch in a meta-training run. Run the checks with:

```
# from the repo root
PYTHONPATH=Implementation/jax_surrogate_environments:path/to/disco_rl \
    python -m ENV002_burgers_afc.validate Implementation/jax_surrogate_environments/ENV002_burgers_afc/validation.png
```

Dependencies: `jax`, `numpy`. Add `matplotlib` for the figure and `disco_rl`
(with its deps) for the wrapper.

## The physics

$$u_t + (u^2/2)_x = \nu u_{xx} + f(x,t) + a(x,t), \qquad x\in[0,2\pi)\ \text{periodic}$$

- **Body / disturbance `f`.** An Ornstein-Uhlenbeck process on Fourier modes
  1..3, with correlation time `forcing_tau`. It is hidden from the agent and is
  the analogue of coherent vortex shedding.
- **Actuators `a`.** `n_actuators` zero-mean Gaussian bumps. Each one is off,
  +A or −A. With `action_mode="joint"` that gives 3^4 = 81 discrete actions;
  `"single"` gives 2n+1 actions, one actuator at a time.
- **Observation.** u at `n_sensors` points, scaled by the uncontrolled u_rms.
  Use `obs_mode="full"` to observe the whole field.

### Drag proxy and reward

On average, the power the body puts into the flow, $P_{in}=\langle f u\rangle$,
equals the dissipation. This is the 1D analogue of drag × U∞:

$$r = -\frac{P_{in} + \max(P_{act},0) - P_{ref}}{P_{ref}} - \lambda\,(\#\text{active actuators})$$

- Positive actuator power is charged, and extraction is not credited. This
  rules out the exploit of driving u against f to make $P_{in}$ negative.
- `reward_mode` can also be `"dissipation"` or `"energy"`.
- If the forcing were white noise in time, $\langle P_{in}\rangle$ would not
  depend on u (Novikov's theorem) and drag would be uncontrollable. That's why
  the forcing is OU.

### Baselines (defaults, 256 episodes)

| controller | reward/step | drag change |
|---|---|---|
| random | −0.37 | −1 % |
| off | 0.00 | 0 % |
| opposition (reactive, sensor-only) | +0.17 | −28 % |
| oracle (sees hidden forcing) | +0.30 | −46 % |

Mean rewards over 64 episodes carry about ±0.03 of statistical noise, because
the largest scales change slowly. Compare controllers on the same seeds, as
`rollout` does.

The gap between opposition and oracle is the part an agent can only reach by
inferring the forcing's phase from sensor history, so it needs memory and
multi-timescale credit assignment. Opposition cuts flow energy much more than
drag (−33 % vs −8 % with small actuators): lowering wake TKE is not the same as
lowering drag.

## Calibration and initial states

On construction (~3 s on CPU) the env runs 64 uncontrolled simulations past
their transient. From these it stores a bank of 512 statistically steady states
for resets, and computes $P_{ref}$, $\varepsilon_{ref}$, $E_{ref}$ and
$u_{ref}$, available as `env.calibration`. Pass `p_ref=...` etc. to fix them,
for example when comparing runs across settings.

## Settings worth varying for a diverse meta-training set

| knob | effect |
|---|---|
| `nu`, `n` | Reynolds number and width of the cascade. Validated: (0.05, 128) default, (0.01, 512). Scale `dt` with 1/n and keep `max_cfl` in `env.calibration` < 1 |
| `forcing_tau` | timescale of the coherent structures vs control interval (`dt*substeps`) |
| `forcing_kmax` | how many large-scale modes drive the flow |
| `n_actuators`, `actuator_width`, `actuator_amp` | control authority (amp ≲ 1 makes drag hard to reduce) |
| `n_sensors`, `obs_mode` | partial vs full observability |
| `actuation_cost` | how much control the agent should spend |
| `episode_len` | horizon (200 steps = 20 time units ≈ 20 forcing correlation times) |

## Validation (all pass)

1. Matches the exact Cole–Hopf solution through shock formation (rel. L2 error ≤ 3e-4).
2. Detailed triad conservation: |ΣT(k)| / max|T| ≈ 1e-7 (float32).
3. Energy budget under control closes to 1.5e-5.
4. Steady-state P_in = ε to within 1 %; statistics change < 1e-4 at dt/2.
5. Shock spectrum slope −2.13 at ν = 0.01.
6. Baselines ordered as expected.
7. Runs through disco_rl's `BatchedJittableEnvironment`; ~47k agent steps/s on 2 CPU cores (batch 32).

## Limitations

1D Burgers has no pressure, so there's no base-pressure or momentum-deficit
drag; the drag proxy is energetic. It has no vortex stretching, and unforced
it's integrable, so not chaotic. At the default ν the forcing and dissipation
ranges overlap, so the flux has no flat inertial plateau. Use ν = 0.01 /
n = 512 for that, at about 8× the cost. Treat it as one environment in the set,
covering inter-scale transfer and hidden coherent forcing, not a substitute for
Navier–Stokes.
