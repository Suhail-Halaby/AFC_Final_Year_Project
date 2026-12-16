# ENV004_boussinesq_afc: a Boussinesq flow-over-topography environment for DiscoRL

A cheap, jittable surrogate for **bluff-body drag control**, built to sit in a
DiscoRL meta-training set next to `ENV002_burgers_afc` and `ENV003_ks_afc`. A
current flows over a submerged obstacle on the bed. The obstacle feels a real
**pressure (form) drag**, the wave resistance. In the transcritical band of
Froude numbers it **sheds solitary waves upstream periodically**, which is the
analogue of vortex shedding. The agent sees a few wave gauges and drives a few
surface-pressure patches (or bed blowing/suction slots) on the obstacle.

ENV002 adds hidden external forcing and an energy cascade, and ENV003 adds
intrinsic chaos. This environment adds body geometry, pressure drag, a
non-local (elliptic) pressure coupling, and self-excited shedding between two
steady regimes.

```
ENV004_boussinesq_afc/
  solver.py     pseudo-spectral Peregrine (1967) equations on variable depth: 2/3 dealiasing,
                RK4, precomputed (I - B)^-1, sponge layers, drag / power / energy diagnostics
  env.py        BoussinesqAFC: disco_rl single-stream interface + make_disco_env(); topographies
  baselines.py  off / random / opposition / best_constant (+ greedy / mpc planners), batched rollout
  validate.py   9 checks + validation.png
  boussinesq_afc_tutorial.ipynb  worked tutorial (figures in tutorial_images/)
```

**Start with `boussinesq_afc_tutorial.ipynb`.** It walks through the
interface, the physics checks, the three flow regimes, what the actuators can
and can't do, how much the sensors reveal, the baselines, a family of variants
for meta-training, and how to plug the environment into DiscoRL or a plain JAX
training loop. Its figures are saved in `tutorial_images/`.

## Quick start

```python
import sys
sys.path.append("Implementation/jax_surrogate_environments")   # from the repo root
sys.path.append("path/to/disco_rl")                            # google-deepmind/disco_rl
from ENV004_boussinesq_afc import make_disco_env, get_config_boussinesq

cfg = get_config_boussinesq(topography="ridge", n_sensors=4, obs_history=4)
env = make_disco_env(batch_size=64, env_settings=cfg)
state, ts = env.reset(jax.random.PRNGKey(0))
state, ts = env.step(state, actions)                     # actions: int32 (64,)
```

`BoussinesqAFC` exposes the same methods as disco_rl's `_SingleStreamCatch`,
`BurgersAFC` and `KSAFC` (`num_actions`, `initial_state`, `episode_reset`,
`step`, `is_terminal`, `render`, `reward`), so `BatchedJittableEnvironment`
wraps it directly. To run the checks:

```
# from the repo root
PYTHONPATH=Implementation/jax_surrogate_environments:path/to/disco_rl \
    python -m ENV004_boussinesq_afc.validate Implementation/jax_surrogate_environments/ENV004_boussinesq_afc/validation.png
```

Dependencies: `jax`, `numpy`, `scipy` (one root-find in `validate.py`). Add
`matplotlib` for the figures, `optax` for the tutorial's decoder study, and
`disco_rl` (with its deps) for the wrapper.

## The physics

Units: $g = 1$ and far-field depth $h_0 = 1$, so lengths are in depths, time is
in $\sqrt{h_0/g}$, and the stream speed $U$ is the Froude number $F$. Work in
the frame of the obstacle. The bed is at $z=-h(x)$ with $h = 1 - b(x)$:

$$\eta_t + \big[(h+\eta)\,u\big]_x = q$$

$$u_t + u u_x + \eta_x = \mathcal{B}\,(u_t + U_0 u_x) - p_x - \frac{q^+ u}{h+\eta} - \frac{c_f\,u|u|}{h+\eta}$$

$$\mathcal{B} v = \tfrac{h}{2}(h v)_{xx} - \tfrac{h^2}{6} v_{xx}$$

- $\eta$ is the surface elevation and $u$ the depth-averaged velocity.
- The first equation is exact conservation of mass.
- $\mathcal{B}$ is Peregrine's dispersive term: the first correction for
  **non-hydrostatic pressure** caused by vertical acceleration.
- **Frame correction.** Peregrine derived his equations for water at rest far
  away. In the obstacle frame the far field moves at $U_0$, so his $u_t$
  becomes $u_t + U_0 u_x$. Without this, waves riding on the current get the
  wrong dispersion relation, and the upstream solitons come out wrong. Check 1
  catches it. Bed-motion terms of Wu's (1987) moving-topography model are
  $O(\mu b)$ and are dropped.
- **Scaling.** The model keeps nonlinearity $\varepsilon = a/h$ and dispersion
  $\mu = (h/\lambda)^2$ to first order, and is meant for Ursell number
  $\varepsilon/\mu = O(1)$. Linear dispersion is
  $\omega = U k \pm k/\sqrt{1 + k^2/3}$. It is accurate for wavelengths longer
  than about 4 depths, which is why obstacles should be at least 2 depths wide.
- **Elliptic coupling.** Because $u_t$ sits inside $\mathcal{B}$, every step
  solves $(I - \mathcal{B})\,u_t = \dots$. This is the 1D counterpart of the
  pressure-Poisson solve in incompressible Navier–Stokes. $h$ doesn't change in
  time, so $(I-\mathcal{B})^{-1}$ is built once and applied as a matrix
  product.

### Nonlinearities

| term | effect | counterpart |
|---|---|---|
| $u u_x$ | advective steepening | the same term as Burgers (ENV002) |
| $(\eta u)_x$ | speed depends on amplitude, $c \approx \sqrt{1+a}$ | crests overtake troughs |
| $b(x)$ inside $h$ | variable coefficients couple the flow to the geometry | the body boundary condition |
| steepening vs. dispersion | **solitary waves**: coherent, particle-like structures | vortices in a wake |

Dispersion stops energy reaching small scales, so there are no shocks, no
cascade and no breaking. Energy leaves the obstacle as radiated waves. Near
$F = 1$ the current moves at the long-wave speed, the obstacle's disturbance
can't radiate away, and nonlinearity takes over: **transcritical resonance**
(forced KdV; Wu 1987, Grimshaw & Smyth 1986).

### Regimes (validation panel c)

| $F$ (at $b = 0.05$) | flow | drag |
|---|---|---|
| < 0.73 | subcritical: steady dip over the obstacle | 0 |
| 0.73 – 1.27 | **transcritical: periodic upstream soliton shedding**, a depression and wave train downstream | > 0 |
| > 1.27 | supercritical: steady symmetric hump | 0 |

Hydraulic theory gives the band edges as $1 \pm \sqrt{3b/2}$, and the exact
upper edge solves $\tfrac32 F^{2/3} - \tfrac12 F^2 = 1 - b$. The solver lands
within 0.03 of both. Unlike Re, the bifurcation parameter has an unsteady
window between two steady regimes.

### Boundary conditions

- **Bed:** no flow through it. This is built into the derivation. The model is
  inviscid with slip, so there is no skin friction unless `friction > 0`.
- **Free surface:** kinematic and dynamic conditions are absorbed into the
  depth-averaged equations. A surface pressure $p$ changes the dynamic
  condition, which is why it works as an actuator.
- **Inflow / outflow:** the domain is periodic, with sponge (relaxation)
  layers at both ends: $-\sigma(x)\eta$ and $-\sigma(x)(u-U)$. They absorb
  outgoing waves and restore the uniform stream, the same role non-reflecting
  outflow conditions play in CFD. Making $U(t)$ fluctuate inside the sponge
  injects the hidden inflow disturbance.
- The topography is tapered to zero inside the sponges.

### Drag, actuators and reward

$$D = \int (\eta + p)\, b_x\, dx \;+\; \int \max(-q,0)\,u\, dx \;-\; \int p\,\eta_x\, dx$$

The terms are:
- the bed pressure on the obstacle's slope (the wave resistance, the analogue
  of $\oint p\,n_x\,ds$);
- the momentum swallowed by suction slots (an intake's ram drag);
- the force of the water surface on a pressure device carried with the obstacle.

$D\,U$ is the power radiated into waves, the analogue of drag × $U_\infty$.
The default reward has the same form as ENV002/ENV003:
$r = -(DU + \max(P_{act},0) - P_{ref})/P_{ref} - \lambda\,\#\text{active}$.
`reward_mode` can also be `drag` or `energy` (wave energy relative to the
stream).

- **`actuator_type="pressure"` (default):** zero-mean Gaussian surface-pressure
  patches over the obstacle, the analogue of plasma actuators or body forcing.
  A pressure $p = -b$ cancels the obstacle exactly: the surface rides at
  $\eta = b$, the depth stays 1, and $D = 0$ (check 6). The agent's patches can
  only approximate that shape.
- **`actuator_type="mass"`:** zero-net-mass bed blowing/suction slots, the
  analogue of synthetic jets. With honest accounting (blown fluid has to be
  accelerated by the stream, and sucked fluid brings its momentum into the
  slot), **steady blowing and suction never pays here**. At every amplitude
  tried, the best constant action is "off". This mirrors the inlet-drag
  penalty of base bleed. It's useful as a hard variant, or as a lesson in
  accounting.

### Mapping onto bluff-body AFC

| bluff-body AFC | this environment |
|---|---|
| bluff body | submerged obstacle (`topography`) |
| Reynolds number | Froude number (and obstacle height) |
| steady wake → vortex shedding | subcritical → transcritical shedding → supercritical |
| vortices | solitary waves |
| pressure-Poisson coupling | the elliptic dispersive operator |
| form drag | wave resistance |
| plasma actuators / body force | surface-pressure patches |
| synthetic jets | bed blowing/suction slots |
| surface pressure taps, wake probes | wave gauges upstream and downstream (`sensor_field="eta"`), or velocity probes |
| free-stream turbulence / gusts | hidden OU fluctuation of the inflow speed |

## Baselines

Defaults, 64 episodes, same flows for every policy:

| controller | reward/step | drag change |
|---|---|---|
| opposition (push crests down, sensor-only) | −0.28 | +24 % |
| random | −0.05 | 0 % |
| off | 0.00 | 0 % |
| **best constant** (open-loop pressure pattern, found by sweep) | **+0.35** | −37 % |

On 8 episodes × 150 steps, the privileged planners `greedy` (+0.34) and `mpc`
with horizon 4 (+0.35) **do not beat** the best constant action (+0.36).
At the defaults, then, the control problem is mainly to *discover* a steady
"virtual reshaping" from reward alone. The obvious reactive law (opposition)
makes drag worse, so a learner has to find the counter-intuitive pattern
(suction over the crest). Variants to push it towards feedback:

- **stronger inflow fluctuations** (`inflow_noise`, `inflow_tau`);
- **`froude` near the band edges**, where drag reacts strongly to $F$;
- **fewer or offset actuators**, which force time-varying patterns;
- **`reward_mode="energy"`**.

Whether these open a feedback gap hasn't been measured yet. `mpc` is the
yardstick (`make_baselines(env, include_planners=True)`).

## Calibration and initial states

On construction (~7 s on CPU) the env runs 32 uncontrolled simulations for 600
time units. That is long enough for the upstream soliton train to reach the
sponge. It stores a bank of 512 states for resets, 25 time units apart, each
with its own inflow fluctuation. It also computes `p_ref`, `d_ref`, `e_ref`,
`eta_ref` and `u_ref`, available as `env.calibration`. Pass any of them as
settings to fix them across runs. If $F$ is outside the transcritical band,
the uncontrolled drag is zero and the env refuses `power`/`drag` rewards with
a clear error.

## Settings worth varying for a diverse meta-training set

| knob | effect |
|---|---|
| `topography` (`gaussian`, `double`, `ridge`, `random` + `topo_seed`, `custom` + `bathymetry`) | body geometry: any smooth submerged shape, as a callable `b(x)` or an array |
| `bump_height`, `bump_width` | blockage and nonlinearity. Band half-width ≈ $\sqrt{3b/2}$. Keep width ≳ 2 depths |
| `froude` | regime (sub / trans / super). Keep $F \le 1$ for clean sponges (see Limitations) |
| `inflow_noise`, `inflow_tau` | hidden disturbance strength and timescale |
| `actuator_type`, `n_actuators`, `actuator_offsets`, `actuator_width`, `actuator_amp` | control authority. Pressure `amp` 0.01–0.04 gives best-constant gains of +0.2 to +0.7 |
| `n_sensors`, `sensor_span`, `sensor_positions`, `sensor_field`, `sensor_noise`, `obs_history`, `obs_stride`, `obs_last_action`, `obs_mode` | partial observability (same options as ENV003) |
| `reward_mode`, `actuation_cost` | the goal |
| `friction` | bed friction (adds dissipation, the analogue of skin friction) |
| `episode_len`, `substeps` | horizon and control interval (default 300 × 1 time unit ≈ 5 shedding periods of ~57) |

## Validation (all pass)

1. Eigenvalues of the linearised solver match $\omega = Uk \pm k/\sqrt{1+k^2/3}$
   to 1e-7, with and without a current.
2. Mass is conserved to 2e-6 under random zero-mean actuation, with no sponges.
3. A solitary wave (a = 0.1) travels at 1.0497, against $\sqrt{1+a}$ = 1.0488,
   and keeps its amplitude to 1.2 %.
4. The drag-producing band is 0.750 ≤ F ≤ 1.250, against hydraulic theory's
   0.726–1.278. Drag is < 1e-4 of peak well outside the band.
5. Mean drag is identical to 4 digits at dt/2 and at n = 512.
6. A surface pressure $p=-b$ removes the drag (residual 5e-8).
7. The sponges absorb an upstream soliton: residual 6.5 % at F = 1.
8. Baselines are ordered random < off ≈ 0 < best constant.
9. Runs through disco_rl's `BatchedJittableEnvironment`. Throughput is
   ~5–7k agent steps/s on 2 CPU cores, at batch 16–256. That is about 20×
   slower than ENV003: each step is 5 RK4 steps with two 256×256 matrix
   products per stage.

## Limitations

- **Sponges at F > 1.** An upstream soliton that the sponge weakens becomes
  slower than the current and drifts back out (31 % of its amplitude returns
  at F = 1.1). Defaults sit at F = 1.0, where every soliton keeps moving
  upstream. The inflow noise occasionally pushes F above 1.
- **Physics left out.**
  - The model is weakly nonlinear and weakly dispersive: upstream solitons
    reach $\eta/h \approx 0.45$ at the defaults, near the top of its range.
  - It has no wave breaking and no viscosity or vorticity.
  - Uncontrolled shedding is periodic, not chaotic; the only stochastic
    element is the inflow fluctuation.
- **Energy budget.** Peregrine's equations conserve energy only to the order
  of the approximation, so no energy-budget check is claimed. The actuator
  power is the leading-order shallow-water expression.
- **Scope.** It's 1D. A 2D version (lift, ship-wave patterns, island wakes)
  would need an iterative solve for $(I-\mathcal{B})$, e.g. GMRES
  preconditioned by the constant-depth FFT inverse.

Treat it as the environment in the set that covers **geometry, pressure drag
and self-excited shedding**, not as a substitute for Navier–Stokes.

## References

- Peregrine, D. H. (1967). Long waves on a beach. *J. Fluid Mech.* 27, 815–827.
- Wu, T. Y. (1987). Generation of upstream advancing solitons by moving disturbances. *J. Fluid Mech.* 184, 75–99.
- Grimshaw, R. H. J. & Smyth, N. (1986). Resonant flow of a stratified fluid over topography. *J. Fluid Mech.* 169, 429–464.
- Baines, P. G. (1995). *Topographic Effects in Stratified Flows*. Cambridge University Press.
