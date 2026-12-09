# JAX cheat sheet for the surrogate environments

Patterns from the `new_to_jax` notebooks, on one page. The numbers in brackets point to the notebook that explains each one.

## Arrays (01)

```python
import jax, jax.numpy as jnp
from jax import lax

x = x.at[i].set(v)          # x[i] = v      (also .add, .multiply, .min, .max)
x = x.at[1:4].add(1.0)      # x[1:4] += 1
np.asarray(jax_array)       # back to NumPy for plotting / saving
u = u.astype(jnp.complex64) # keep dtypes stable (scan carries, state fields)
```

- Default dtype is **float32**. Do one-off precise setup in float64 NumPy, then cast (`solver.make_grid`).
- **Out-of-bounds indexing doesn't raise.** Reads clamp and writes are dropped. Assert your index ranges.

## jit (02)

```python
f = jax.jit(f)                                    # compile; the first call is slow
f = jax.jit(f, static_argnames=("n_steps",))      # args that set shapes / loop lengths
out.block_until_ready()                           # before stopping a timer
jax.debug.print("x = {}", x)                      # print runtime values inside jit
with jax.disable_jit(): ...                       # run eagerly to debug
jax.config.update("jax_debug_nans", True)         # find where NaNs appear
```

| ❌ inside jit | ✅ instead |
|---|---|
| `if x > 0:` (traced `x`) | `jnp.where(x > 0, a, b)` / `lax.cond(x > 0, f, g, arg)` |
| `x[x > 0].sum()` | `jnp.sum(x, where=x > 0)` / `jnp.where(x > 0, x, 0).sum()` |
| `jnp.zeros(n)` with traced `n` | make `n` static |
| `print(x)` for values | `jax.debug.print` |
| mutate globals / `self` | return new values |

`if self.cfg["mode"] == "drag":` is **fine**: it's a Python value, decided at trace time.
Globals and `self.*` are **baked in as constants** when a function is compiled.

## Random numbers (03)

```python
key = jax.random.PRNGKey(seed)                  # or jax.random.key(seed) (new style)
key, sub = jax.random.split(key)                # keep one, use one
k1, k2, k3 = jax.random.split(key, 3)           # one key per purpose
keys = jax.random.split(key, n)                 # one per env (vmap) or per step (scan)
k_i = jax.random.fold_in(key, i)                # key from an integer index

jax.random.normal(k, shape)        jax.random.uniform(k, shape, minval=a, maxval=b)
jax.random.randint(k, shape, lo, hi)  jax.random.categorical(k, logits)  jax.random.bernoulli(k, p, shape)
```

**Never use the same key for two different draws.** The draws come out perfectly correlated, and nothing warns you.

## Pytrees and vmap (04)

```python
jax.tree.map(f, tree)                 # f on every leaf
jax.tree.map(f, tree_a, tree_b)       # zip two same-structure trees
jax.tree.map(jnp.shape, state)        # inspect a state
jax.tree.map(lambda a: a[i], batch)   # pull out env i
state._replace(t=state.t + 1)         # 'update' a NamedTuple

batched = jax.vmap(f)                          # map over axis 0 of every arg
jax.vmap(f, in_axes=(0, None))(xs, shared)     # None = broadcast
obs, s = jax.vmap(env.reset)(jax.random.split(key, B))     # batch of envs

# auto-reset (LangevinWake.step)
pick = lambda a, b: jax.tree.map(lambda u, v: jnp.where(done, u, v), a, b)
state = pick(reset_state, next_state)
```

## Loops (05)

```python
carry, ys = lax.scan(f, init, xs)              # f(carry, x) -> (carry, y); ys stacked on axis 0
carry, ys = lax.scan(f, init, None, length=n)  # no inputs
carry, ys = lax.scan(f, init, keys)            # stochastic: one key per step
_, G = lax.scan(f, g0, rewards, reverse=True)  # backwards in time (returns-to-go)
x = lax.fori_loop(0, n, lambda i, x: ..., x0)  # carry only
x = lax.while_loop(cond_fn, body_fn, x0)       # data-dependent; NO reverse-mode grad; add a max-steps cap
```

The env structure: an **outer scan over control steps**, each holding an action fixed for an **inner scan over solver substeps**.
The carry must keep **identical shapes and dtypes**. Only output what you need (`ys` are stored for every step).

## Gradients (06)

```python
jax.grad(loss)(params, ...)                         # scalar loss; grad w.r.t. arg 0 (any pytree)
val, g = jax.value_and_grad(loss)(params, ...)
(val, aux), g = jax.value_and_grad(loss, has_aux=True)(params, ...)
jax.grad(f, argnums=1)                              # w.r.t. another arg
jax.jacfwd(f), jax.jacrev(f), jax.hessian(f)
lax.stop_gradient(target)                           # treat as a constant (TD targets, rollout data)

opt = optax.adam(3e-3); opt_state = opt.init(params)
updates, opt_state = opt.update(grads, opt_state, params)
params = optax.apply_updates(params, updates)
```

- Discrete actions have no useful gradient, so use the **score-function** surrogate `-(log_prob(a) * advantage).mean()`.
- **NaN trap:** `jnp.where` differentiates both branches. `sqrt` and `norm` at 0 need the double-`where` fix.
- Integers aren't differentiable. Long scans store every carry for backprop; see `jax.checkpoint` if memory runs out.

## The template (07)

```python
@jax.jit
def train_step(params, opt_state, key):
    traj = collect(lax.stop_gradient(params), key)     # vmap(env) inside scan(time)
    grads = jax.grad(loss_fn)(params, *traj)
    updates, opt_state = opt.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, traj[-1].mean()
```

## Checklist for a new environment

- [ ] Config stored on `self` as Python values; never mutated after `__init__`.
- [ ] State is a pytree (`NamedTuple` or dict) of **arrays only**, with fixed dtypes (`.astype(...)`).
- [ ] `reset(key)` and `step(key, state, action)` are pure; every random draw gets its own split key.
- [ ] Fixed episode length; `done` drives masking or auto-reset, never early exit.
- [ ] Substeps in `lax.scan`, not a Python `for`.
- [ ] Tested: `jax.jit(env.step)`, `jax.vmap(env.step)`, dtype of the state after a step, reset at episode end.
- [ ] Baselines (off, random, a hand-designed controller) before training anything.
