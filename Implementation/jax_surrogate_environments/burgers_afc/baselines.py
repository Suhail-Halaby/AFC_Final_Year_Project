"""Reference controllers and a batched rollout helper for BurgersAFC.

These are baselines for reporting results, and sanity bounds for a learnt rule:
    off          no actuation (reward ~ 0 by construction)
    random       uniform random action
    opposition   each actuator pushes against the local sensed velocity
                 (reactive, sensor-only; the classic AFC baseline)
    oracle       sees the hidden body forcing and picks the action that best
                 cancels it (privileged information, so a soft upper bound for
                 an agent that must infer the forcing from sensor history)

Every policy has the signature policy(rng, obs, state) -> int32 action.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from burgers_afc import solver as S


def make_baselines(env):
    n_act = env.cfg["n_actuators"]
    if env.cfg["action_mode"] != "joint":
        raise NotImplementedError("baselines assume action_mode='joint'")
    if env.cfg["obs_mode"] != "sensors":
        raise NotImplementedError("baselines assume obs_mode='sensors'")
    # Sensor nearest each actuator.
    near = jnp.asarray([int(np.argmin(np.abs(env.sensor_positions - xa)))
                        for xa in env.actuator_positions])
    place = 3 ** jnp.arange(n_act - 1, -1, -1)

    def signs_to_action(s):
        digit = jnp.where(s > 0, 1, jnp.where(s < 0, 2, 0))
        return jnp.sum(digit * place).astype(jnp.int32)

    def off(rng, obs, state):
        return jnp.int32(0)

    def random(rng, obs, state):
        return jax.random.randint(rng, (), 0, env.num_actions)

    def opposition(rng, obs, state):
        return signs_to_action(-jnp.sign(obs[near]))

    amp_table = env._actions.astype(jnp.complex64) * env.cfg["actuator_amp"]
    act_fields = amp_table @ env._act_hat                          # (A, nk)

    def oracle(rng, obs, state):
        resid = env._forcing_hat(state["f"])[None, :] + act_fields
        err = jnp.sum(env.grid.weight * jnp.abs(resid) ** 2, axis=1)
        return jnp.argmin(err).astype(jnp.int32)

    return dict(off=off, random=random, opposition=opposition, oracle=oracle)


def rollout(env, policy, batch=64, steps=None, seed=0, keep_fields=False):
    """Runs `batch` independent episodes. Returns a dict of stacked arrays.

    Keys: reward (B,T), diag (B,T,4) = [P_in, P_act, eps, E],
          E_k, Pi_k (B,T,nk) spectra, and u (B,T,n) if keep_fields.
    """
    steps = steps or env.cfg["episode_len"]
    g = env.grid

    def one(rng):
        r0, rng = jax.random.split(rng)
        s0 = env.initial_state(r0)

        def body(s, rng):
            ra, rs = jax.random.split(rng)
            s = env.step(rs, s, policy(ra, env.render(s), s))
            out = dict(reward=s["reward"], diag=s["diag"],
                       E_k=S.energy_spectrum(s["u_hat"], g),
                       Pi_k=S.energy_flux(s["u_hat"], g),
                       E_end=S.energy(s["u_hat"], g))
            if keep_fields:
                out["u"] = S.to_physical(s["u_hat"], g)
            return s, out

        _, out = jax.lax.scan(body, s0, jax.random.split(rng, steps))
        out["E_start"] = S.energy(s0["u_hat"], g)
        return out

    keys = jax.random.split(jax.random.PRNGKey(seed), batch)
    return jax.tree.map(np.asarray, jax.jit(jax.vmap(one))(keys))
