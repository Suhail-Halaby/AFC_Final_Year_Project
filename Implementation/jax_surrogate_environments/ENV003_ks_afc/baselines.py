"""Reference controllers and a batched rollout helper for KSAFC.

Baselines for reporting results, and sanity bounds for a learnt rule:
    off          no actuation (reward ~ 0 by construction)
    random       uniform random action
    opposition   each actuator pushes against the velocity at the sensor
                 nearest to it (reactive, sensor-only; the classic AFC baseline)
    greedy       sees the full state and simulates every action one control
                 step ahead, picking the best reward (privileged, but myopic)
    mpc          as greedy, but scores each action held for `mpc_horizon`
                 control steps (privileged short-horizon planning with a
                 perfect model; strong at the defaults but NOT an upper bound:
                 at L = 36, with weak actuators, or in 'target' mode it can
                 lose to opposition or even to 'off')

Every policy has the signature policy(rng, obs, state) -> int32 action.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import solver as S


def make_baselines(env, mpc_horizon: int = 8):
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

    # Opposition needs u at the sensors in the newest frame.
    if c["obs_mode"] == "sensors" and c["sensor_field"] in ("u", "both"):
        L = c["length"]
        dist = np.abs((env.sensor_positions[None, :] - env.actuator_positions[:, None]
                       + L / 2) % L - L / 2)
        near = jnp.asarray(np.argmin(dist, axis=1))

        def opposition(rng, obs, state):
            return signs_to_action(-jnp.sign(obs[near]))
        pols["opposition"] = opposition

    def lookahead(horizon):
        def policy(rng, obs, state):
            def score(signs):
                def body(carry, _):
                    u, acc = carry
                    u, d = env._advance(u, signs)
                    return (u, acc + env._reward(d, signs)), None
                (_, acc), _ = jax.lax.scan(body, (state["u_hat"], 0.0), None, length=horizon)
                return acc
            return jnp.argmax(jax.vmap(score)(env._actions)).astype(jnp.int32)
        return policy

    pols["greedy"] = lookahead(1)
    pols["mpc"] = lookahead(mpc_horizon)
    return pols


def rollout(env, policy, batch=64, steps=None, seed=0, keep_fields=False):
    """Runs `batch` independent episodes. Returns a dict of stacked numpy arrays.

    Keys: reward (B,T), diag (B,T,5) = [P_prod, P_act, D, E, dist2], action (B,T),
          E_k, Pi_k (B,T,nk) spectra, E_end (B,T), E_start (B,),
          and u (B,T,n), obs (B,T,obs_size) if keep_fields.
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
                       E_k=S.energy_spectrum(s["u_hat"], g),
                       Pi_k=S.energy_flux(s["u_hat"], g),
                       E_end=S.energy(s["u_hat"], g))
            if keep_fields:
                out["u"] = S.to_physical(s["u_hat"], g)
                out["obs"] = env.render(s)
            return s, out

        _, out = jax.lax.scan(body, s0, jax.random.split(rng, steps))
        out["E_start"] = S.energy(s0["u_hat"], g)
        return out

    keys = jax.random.split(jax.random.PRNGKey(seed), batch)
    return jax.tree.map(np.asarray, jax.jit(jax.vmap(one))(keys))
