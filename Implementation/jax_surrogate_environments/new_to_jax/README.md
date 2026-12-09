# new_to_jax: a JAX introduction for working on the surrogate environments

This folder teaches the parts of [JAX](https://docs.jax.dev) you need to read, modify and build the
environments in `jax_surrogate_environments/` (`ENV002_burgers_afc`, `ENV001_langevin_wake`) and to train agents on them.
It assumes you know Python and NumPy. It doesn't assume any JAX, RL or GPU experience.

Each notebook builds on the previous one. Every example is drawn from, or modelled on, the code in this
repository. Every notebook ends with exercises and worked solutions: try the exercises before scrolling down.

| # | notebook | what you learn | ~time |
|---|---|---|---|
| 01 | [`01_arrays_and_purity.ipynb`](01_arrays_and_purity.ipynb) | `jax.numpy`, immutability and `.at[]`, `float32`/`complex64`, pure functions, `jnp.fft` | 30 min |
| 02 | [`02_jit_and_tracing.ipynb`](02_jit_and_tracing.ipynb) | `jit`, tracing, timing correctly, `jnp.where`/`lax.cond`, static args and shapes, debugging | 45 min |
| 03 | [`03_random_numbers.ipynb`](03_random_numbers.ipynb) | PRNG keys, `split`, `fold_in`, never reusing keys, the OU forcing from `ENV002_burgers_afc` | 30 min |
| 04 | [`04_pytrees_and_vmap.ipynb`](04_pytrees_and_vmap.ipynb) | pytree states, `vmap`, `in_axes`, per-env keys, domain randomisation, auto-reset | 45 min |
| 05 | [`05_loops_and_scan.ipynb`](05_loops_and_scan.ipynb) | `lax.scan`, nested substep/control loops, `fori_loop`, `while_loop`, the bistable wake SDE | 45 min |
| 06 | [`06_autodiff.ipynb`](06_autodiff.ipynb) | `grad`, pytrees of parameters, differentiating through a simulation, REINFORCE, `optax`, NaN traps | 60 min |
| 07 | [`07_capstone_env_and_agent.ipynb`](07_capstone_env_and_agent.ipynb) | build a jittable flow-control env from scratch, benchmark it, train a policy fully inside `jit`, run the repo's envs | 60 min |

[`cheatsheet.md`](cheatsheet.md) puts the patterns from all seven notebooks on one page. Keep it open while you work on the environments.

## Setup

```bash
pip install -U jax optax matplotlib jupyter      # CPU is enough for everything here
# GPU (Linux/WSL with CUDA 12): pip install -U "jax[cuda12]"
```

Open the notebooks from this folder, so that notebook 07's `sys.path.append("..")` finds `ENV002_burgers_afc`.
They were last run end to end with JAX 0.12.1 on a 2-core CPU, where each notebook takes between a few seconds and about a minute.
Outputs are saved in the notebooks, so you can also read them on GitHub without running anything.

## The five ideas to take away

1. **Pure functions.** An environment is `step(key, state, action) -> new state`. Nothing is hidden in the object, and `self` only holds constants.
2. **`jit` traces, then compiles.** Python runs once on placeholders. Values can't drive Python `if`s or shapes; use `jnp.where`, `lax.cond` or static arguments instead.
3. **Explicit randomness.** Split keys and never reuse one.
4. **Write for one, `vmap` for many.** Batch over keys and states, not by hand.
5. **Loop with `lax.scan`.** Substeps inside control steps inside training iterations, all on the device. `grad` works through all of it.

## Where to go next

- `../ENV002_burgers_afc/burgers_afc_tutorial.ipynb` and `../ENV001_langevin_wake/langevin_wake_tutorial.ipynb`
- [JAX: the sharp bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)
- [Official JAX tutorials](https://docs.jax.dev/en/latest/tutorials.html) and [Optax docs](https://optax.readthedocs.io)
