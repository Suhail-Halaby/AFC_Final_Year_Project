"""Reference controllers and a batched rollout helper for BoussinesqAFC.

Baselines for reporting results, and sanity bounds for a learnt rule:
    off            no actuation (reward ~ 0 by construction)
    random         uniform random action
    opposition     each actuator pushes against the surface elevation at the
                   sensor nearest to it: suction under a crest, blowing under a
                   trough (reactive, sensor-only; the classic AFC baseline)
    best_constant  the single action that scores best when held for a whole
                   episode, found by sweeping every action over a few bank
                   states (open-loop "steady blowing"; computed once, ~10 s)
    greedy / mpc   see the full state and simulate every action 1 or
                   `mpc_horizon` control steps ahead (privileged planning with a
                   perfect model; expensive, so not run by validate.py)

Every policy has the signature policy(rng, obs, state) -> int32 action.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import solver as S


def best_constant_action(env, n_states=8, steps=None, seed=123):
    """Index of the action with the best mean reward when held constant."""
    steps = steps or min(env.cfg["episode_len"], 200)
    keys = jax.random.split(jax.random.PRNGKey(seed), n_states)
    s0 = jax.vmap(env.initial_state)(keys)

    def score(a):
        def one(s, rng):
            def body(s, r):
                s = env.step(r, s, a)
                return s, s["reward"]
            _, r = jax.lax.scan(body, s, jax.random.split(rng, steps))
            return r.mean()
        return jax.vmap(one)(s0, keys).mean()

    scores = jax.jit(jax.vmap(score))(jnp.arange(env.num_actions))
    return int(jnp.argmax(scores)), np.asarray(scores)


def make_baselines(env, mpc_horizon: int = 4, include_planners: bool = False):
    c = env.cfg
    n_act = c["n_actuators"]
    if c["action_mode"] != "joint":
        raise NotImplementedError("baselines assume action_mode='joint'")
    place = 3 ** jnp.arange(n_act - 1, -1, -1)

    def signs_to_action(s):
        digit = jnp.where(s > 0, 1, jnp.where(s < 0, 2, 0))
        return jnp.sum(digit * place).astype(jnp.int32)

    def off(rng, obs, state):
        return jnp.int32(0)

    def random(rng, obs, state):
        return jax.random.randint(rng, (), 0, env.num_actions)

    pols = dict(off=off, random=random)

    # Opposition needs eta at the sensors in the newest frame.
    if c["obs_mode"] == "sensors" and c["sensor_field"] in ("eta", "both"):
        L = c["length"]
        dist = np.abs((env.sensor_positions[None, :] - env.actuator_positions[:, None]
                       + L / 2) % L - L / 2)
        near = jnp.asarray(np.argmin(dist, axis=1))
        # A mass source raises eta and a surface pressure lowers it.
        sgn = -1.0 if c["actuator_type"] == "mass" else 1.0

        def opposition(rng, obs, state):
            return signs_to_action(sgn * jnp.sign(obs[near]))
        pols["opposition"] = opposition

    a_best, _ = best_constant_action(env)

    def best_constant(rng, obs, state):
        return jnp.int32(a_best)
    pols["best_constant"] = best_constant

    if include_planners:
        def lookahead(horizon):
            def policy(rng, obs, state):
                def score(signs):
                    def body(carry, _):
                        s, acc = carry
                        s, d = env._advance(s, state["dU"], signs)
                        return (s, acc + env._reward(d, signs)), None
                    (_, acc), _ = jax.lax.scan(body, (state["s"], 0.0), None, length=horizon)
                    return acc
                return jnp.argmax(jax.vmap(score)(env._actions)).astype(jnp.int32)
            return policy
        pols["greedy"] = lookahead(1)
        pols["mpc"] = lookahead(mpc_horizon)
    return pols


def rollout(env, policy, batch=64, steps=None, seed=0, keep_fields=False):
    """Runs `batch` independent episodes. Returns a dict of stacked numpy arrays.

    Keys: reward (B,T), diag (B,T,5) = [D, P_act, P_drag, E_w, U], action (B,T),
          mass (B,T), and eta, u (B,T,n), obs (B,T,obs_size) if keep_fields.
    """
    steps = steps or env.cfg["episode_len"]
    g = env.grid

    def one(rng):
        r0, rng = jax.random.split(rng)
        s0 = env.initial_state(r0)

        def body(s, rng):
            ra, rs = jax.random.split(rng)
            a = policy(ra, env.render(s), s)
            s = env.step(rs, s, a)
            out = dict(reward=s["reward"], diag=s["diag"], action=a,
                       mass=S.mass(s["s"], g))
            if keep_fields:
                out["eta"] = s["s"][0]
                out["u"] = s["s"][1]
                out["obs"] = env.render(s)
            return s, out

        _, out = jax.lax.scan(body, s0, jax.random.split(rng, steps))
        return out

    keys = jax.random.split(jax.random.PRNGKey(seed), batch)
    return jax.tree.map(np.asarray, jax.jit(jax.vmap(one))(keys))
