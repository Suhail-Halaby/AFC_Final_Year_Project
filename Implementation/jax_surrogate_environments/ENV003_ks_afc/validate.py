"""Validation suite for the KS solver and the KSAFC environment.

    python -m ENV003_ks_afc.validate [figure.png]

Checks
  1. Linear growth rates match sigma(k) = k^2 - k^4.
  2. ETDRK4 convergence order in dt climbs to 4 (float64).
  3. Detailed conservation: sum_k T(k) = 0 (dealiasing working).
  4. Energy budget closes under control: dE = int (P_prod - D + P_act) dt.
  5. Zero-mean actuation conserves <u>.
  6. Steady state: <P_prod> = <D> (uncontrolled).
  7. Equilibria E1, E2, E3 (L = 22) match Cvitanovic et al. (2010) energies.
  8. Leading Lyapunov exponent at L = 22 is ~0.04-0.05.
  9. Statistics converged in dt and in n.
 10. Off-grid spectral sensors match the field at grid points.
 11. Baselines ordered random < off ~ 0 < greedy < opposition < mpc.
 12. (if disco_rl is importable) runs through BatchedJittableEnvironment.
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import solver as S
from .baselines import make_baselines, rollout
from .env import KSAFC

RESULTS = []

# Equilibrium energies E = 1/2 <u^2> at L = 22 (Cvitanovic, Davidchack & Siminos 2010).
E_LIT = (0.2609, 0.4382, 1.5876)


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def _x64():
    """Context manager enabling float64 (jax.enable_x64 or the older experimental one)."""
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64
    return enable_x64()


def growth_rates(n=64, length=22.0, dt=0.05, amp=1e-6, T=2.0, max_decay=15.0):
    """Measured linear growth rate of each mode from a tiny-amplitude start.
    Modes that would decay by more than e^max_decay over T are skipped."""
    g = S.make_grid(n, length, dt)
    nk = n // 2 + 1
    kk = S.wavenumbers(n, length)
    active = int(np.sum(np.abs(kk**2 - kk**4) * T < max_decay))
    # One small mode at a time (vmapped), so the nonlinearity stays negligible.
    m = jnp.arange(1, active)
    u0 = jax.vmap(lambda mm: jnp.zeros(nk, jnp.complex64).at[mm].set(amp * n / 2))(m)
    steps = int(round(T / dt))
    uT = jax.jit(jax.vmap(lambda u: S.integrate(u, g, steps)))(u0)
    a0 = np.abs(np.asarray(u0)[np.arange(len(m)), np.asarray(m)])
    aT = np.abs(np.asarray(uT)[np.arange(len(m)), np.asarray(m)])
    sigma = np.log(aT / a0) / T
    k = np.asarray(g.k)[1:active]
    return k, sigma, k**2 - k**4


def time_order(env, T=2.0, dts=(0.1, 0.05, 0.025, 0.0125), dt_ref=0.001):
    """Self-convergence in float64 (float32 round-off would hide 4th order)."""
    with _x64():
        u0 = jnp.asarray(np.asarray(env._bank_u[0]), jnp.complex128)
        def solve(dt):
            g = S.make_grid(env.cfg["n"], env.cfg["length"], dt, dtype=jnp.float64)
            return np.asarray(S.to_physical(S.integrate(u0, g, int(round(T / dt))), g))
        ref = solve(dt_ref)
        errs = np.array([np.linalg.norm(solve(dt) - ref) / np.linalg.norm(ref) for dt in dts])
    order = np.log2(errs[:-1] / errs[1:])          # local order between successive dt
    return np.asarray(dts), errs, order


def lyapunov(env, batch=16, T=1000.0, renorm=1.0):
    """Leading Lyapunov exponent from the tangent dynamics (jax.jvp)."""
    g = env.grid
    steps = int(round(renorm / g.dt))
    flow = lambda u: S.integrate(u, g, steps)

    def one(u, key):
        v = S.to_spectral(jax.random.normal(key, (g.n,)), g)
        v = v / jnp.sqrt(jnp.sum(jnp.abs(v) ** 2))
        def body(c, _):
            u, v = c
            u, v = jax.jvp(flow, (u,), (v,))
            nv = jnp.sqrt(jnp.sum(jnp.abs(v) ** 2))
            return (u, v / nv), jnp.log(nv)
        _, logs = jax.lax.scan(body, (u, v), None, length=int(T / renorm))
        return logs

    keys = jax.random.split(jax.random.PRNGKey(5), batch)
    logs = np.asarray(jax.jit(jax.vmap(one))(env._bank_u[:batch], keys))
    burn = int(50 / renorm)
    per_run = logs[:, burn:].mean(axis=1) / renorm
    return per_run.mean(), per_run.std() / np.sqrt(batch), logs


def run_checks():
    out = {}

    # 1. Linear growth -----------------------------------------------------
    k, sig, sig_th = growth_rates()
    out["growth"] = (k, sig, sig_th)
    err = np.max(np.abs(sig - sig_th) / np.maximum(1.0, np.abs(sig_th)))
    check("Linear growth sigma = k^2 - k^4", err < 1e-3,
          f"max error {err:.1e} over {len(k)} modes ({int((sig_th > 0).sum())} unstable)")

    # Environment + baselines ---------------------------------------------
    t0 = time.time()
    env = KSAFC()
    cal = env.calibration
    print(f"  env built + calibrated in {time.time() - t0:.1f}s: "
          + ", ".join(f"{k_}={v:.3f}" for k_, v in cal.items()))
    out["env"] = env

    # 2. Temporal order -----------------------------------------------------
    dts, errs, order = time_order(env)
    out["order"] = (dts, errs, order)
    # Cox-Matthews ETDRK4 shows mild order reduction on stiff problems
    # (Hochbruck & Ostermann 2005): the local order climbs towards 4 as dt -> 0.
    ok = np.all(np.diff(order) > 0) and 3.4 < order[-1] < 4.2 and order[0] > 3.0
    check("ETDRK4 order in dt (float64)", ok,
          f"local order {', '.join(f'{o:.2f}' for o in order)} (-> 4); rel. error {errs[1]:.0e} at dt = {dts[1]}")

    # 3. Detailed conservation ----------------------------------------------
    T = np.asarray(S.transfer_spectrum(env._bank_u[0], env.grid))
    check("sum_k T(k) = 0", abs(T.sum()) < 1e-5 * np.abs(T).max(),
          f"|sum T| / max|T| = {abs(T.sum()) / np.abs(T).max():.1e}")

    pols = make_baselines(env)
    t0 = time.time()
    runs = {name: rollout(env, pol, batch=64 if name != "mpc" else 32, seed=1,
                          keep_fields=(name in ("off", "opposition", "mpc")))
            for name, pol in pols.items()}
    print(f"  baselines rolled out in {time.time() - t0:.1f}s")
    out["runs"] = runs

    # 4. Energy budget under control ------------------------------------------
    r = runs["opposition"]
    dE = r["E_end"][:, -1] - r["E_start"]
    integ = env._ctrl_dt * (r["diag"][..., 0] - r["diag"][..., 2] + r["diag"][..., 1]).sum(1)
    scale = env._ctrl_dt * r["diag"][..., 2].sum(1)
    rel = np.abs(dE - integ) / scale
    check("Energy budget closes (controlled)", rel.max() < 0.01,
          f"|dE - int(P_prod - D + P_act)dt| / int(D)dt: mean {rel.mean():.1e}, max {rel.max():.1e}")

    # 5. Mean conservation ----------------------------------------------------
    umean = np.abs(r["u"].mean(axis=-1)).max()
    check("<u> conserved under actuation", umean < 1e-4, f"max |<u>| over 64 controlled episodes = {umean:.1e}")

    # 6. Steady state ----------------------------------------------------------
    check("Steady state: <P_prod> = <D> (uncontrolled)",
          abs(cal["p_ref"] - cal["d_ref"]) / cal["d_ref"] < 0.01,
          f"P_ref={cal['p_ref']:.4f}, D_ref={cal['d_ref']:.4f}, chaotic runs {cal['frac_chaotic']:.0%}")

    # 7. Equilibria --------------------------------------------------------------
    eqs = env.equilibria
    out["eqs"] = eqs
    res32 = [float(jnp.max(jnp.abs(S.rhs_hat(jnp.asarray(e["u_hat"], jnp.complex64),
                                              jnp.zeros_like(jnp.asarray(e["u_hat"], jnp.complex64)),
                                              env.grid))) / env.grid.n) for e in eqs]
    ens = [e["energy"] for e in eqs]
    ok = len(eqs) == 3 and all(abs(a - b) < 5e-4 for a, b in zip(ens, E_LIT))
    check("Equilibria E1-E3 (L = 22)", ok,
          "energies " + ", ".join(f"{e:.4f}" for e in ens) + f" vs lit. {E_LIT}; "
          f"Newton residual {max(e['residual'] for e in eqs):.0e} (f64), {max(res32):.0e} (f32 solver)")

    # 8. Lyapunov exponent ---------------------------------------------------------
    lam, lam_se, logs = lyapunov(env)
    out["lyap"] = (lam, lam_se, logs)
    check("Leading Lyapunov exponent (L = 22)", 0.035 < lam < 0.055,
          f"lambda_1 = {lam:.4f} +/- {lam_se:.4f} (literature ~0.043-0.048); Lyapunov time {1 / lam:.0f}")

    # 9. Convergence of statistics -------------------------------------------------
    env_dt = KSAFC(dt=env.cfg["dt"] / 2, substeps=2 * env.cfg["substeps"])
    env_n = KSAFC(n=128)
    keys = ("d_ref", "e_ref")
    dev_dt = max(abs(env_dt.calibration[k_] - cal[k_]) / cal[k_] for k_ in keys)
    dev_n = max(abs(env_n.calibration[k_] - cal[k_]) / cal[k_] for k_ in keys)
    check("Statistics converged in dt and n", max(dev_dt, dev_n) < 0.03,
          f"max rel. change in <D>, <E>: {dev_dt:.1e} at dt/2, {dev_n:.1e} at n=128 "
          f"(statistical error ~1%: chaotic runs diverge, so only averages can agree)")

    # 10. Sensors ------------------------------------------------------------------
    xg = np.asarray(env.grid.x)
    env_s = KSAFC(sensor_positions=tuple(xg[::5]), sensor_field="both", bank_runs=4, bank_per_run=1)
    st = env_s.initial_state(jax.random.PRNGKey(0))
    s_val = np.asarray(env_s.sensors_clean(st))
    u_hat = st["u_hat"]
    u = np.asarray(S.to_physical(u_hat, env_s.grid))[::5]
    ux = np.asarray(S.to_physical(S.derivative_hat(u_hat, env_s.grid), env_s.grid))[::5]
    err_s = max(np.abs(s_val[:len(u)] - u).max(), np.abs(s_val[len(u):] - ux).max())
    check("Spectral sensors = field at grid points", err_s < 1e-4, f"max error {err_s:.1e} (u and u_x)")

    # 11. Baseline ordering --------------------------------------------------------
    R = {n_: float(v["reward"].mean()) for n_, v in runs.items()}
    out["rewards"] = R
    ok = (R["random"] < R["off"] < R["greedy"] < R["opposition"] < R["mpc"]) and abs(R["off"]) < 0.03
    check("Baselines ordered", ok, ", ".join(f"{n_} {v:+.3f}" for n_, v in R.items()))

    # 12. disco_rl wrapper ---------------------------------------------------------
    try:
        from .env import make_disco_env, get_config_ks
        denv = make_disco_env(16, get_config_ks(episode_len=20, obs_history=2, sensor_noise=0.05))
        st, ts = denv.reset(jax.random.PRNGKey(0))
        step = jax.jit(denv.step)
        ends = 0
        for _ in range(45):
            st, ts = step(st, jnp.zeros(16, jnp.int32))
            ends += int((ts.step_type == 2).sum())
        check("disco_rl BatchedJittableEnvironment", ends == 32 and np.isfinite(ts.reward).all(),
              f"obs {tuple(ts.observation.shape)}, {denv.single_action_spec().maximum + 1} actions, "
              f"{ends} episode ends in 45 steps")
    except ImportError as e:
        print(f"[SKIP] disco_rl wrapper ({e})")
    return out


def make_figure(out, path="validation.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COL = dict(off="#257de0", opposition="#f47230", mpc="#00b894", greedy="#8e6bd1", random="#999999")
    LABEL = dict(off="Uncontrolled", opposition="Opposition", mpc="MPC (full state)",
                 greedy="Greedy (full state)", random="Random")
    div = LinearSegmentedColormap.from_list(
        "bluered", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    env, runs = out["env"], out["runs"]
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)
    for a in axs.flat:
        a.set_axisbelow(True)

    # (a) growth rates
    ax = axs[0, 0]
    k, sig, sig_th = out["growth"]
    kk = np.linspace(0, k.max(), 300)
    ax.plot(kk, kk**2 - kk**4, color=INK2, lw=1.5, label=r"theory $k^2-k^4$")
    ax.plot(k, sig, "o", ms=4, mfc="white", mec=COL["off"], mew=1.2, label="solver (L = 22 modes)")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set(xlim=(0, 1.5), ylim=(-1.6, 0.4), xlabel="k", ylabel=r"growth rate $\sigma$",
           title="(a) Linear growth rates")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(color=GRID, lw=0.6)

    # (b, c) space-time
    T_show = 400
    tt = np.arange(T_show) * env._ctrl_dt
    xg = np.asarray(env.grid.x)
    vmax = 3.0
    for ax, name, ttl in ((axs[0, 1], "off", "(b) u(x,t), uncontrolled"),
                          (axs[0, 2], "opposition", "(c) u(x,t), opposition control")):
        im = ax.pcolormesh(xg, tt, runs[name]["u"][0, :T_show], cmap=div, vmin=-vmax, vmax=vmax,
                           shading="auto", rasterized=True)
        ax.set(xlabel="x", ylabel="t", title=ttl)
        for xa in env.actuator_positions:
            ax.axvline(xa, color=INK, lw=0.6, ls=(0, (2, 3)))
        ax.plot(env.sensor_positions, np.full(len(env.sensor_positions), tt[-1]), "v",
                color=INK, ms=5, clip_on=False)
    cb = fig.colorbar(im, ax=axs[0, 1:], shrink=0.85, pad=0.01)
    cb.set_label("u  (dotted: actuators, triangles: sensors; same initial state)")

    # (d) equilibria
    ax = axs[1, 0]
    shades = ["#9dc8f7", "#338ced", "#0f4a96"]
    xf = np.linspace(0, env.cfg["length"], 400)
    for i, (e, c_) in enumerate(zip(out["eqs"], shades)):
        h = e["u_hat"]
        kf = S.wavenumbers(env.cfg["n"], env.cfg["length"])
        w = np.ones_like(kf) * 2; w[0] = 1
        uf = np.real(np.exp(1j * kf[None, :] * xf[:, None]) @ (w * h)) / env.cfg["n"]
        ax.plot(xf, uf, color=c_, lw=2, label=f"E{i + 1}  (E = {e['energy']:.3f})")
    ax.set(xlabel="x", ylabel="u", title="(d) Equilibria at L = 22 (Newton)", ylim=(-3.9, 3.0))
    ax.legend(fontsize=8, loc="lower center", ncol=3, handlelength=1.2, columnspacing=1.0)
    ax.grid(color=GRID, lw=0.6)

    # (e) spectra
    ax = axs[1, 1]
    kmax = int(np.asarray(env.grid.mask).sum()) - 1
    kg = np.asarray(env.grid.k)
    for name in ("off", "opposition", "mpc"):
        Ek = runs[name]["E_k"].mean(axis=(0, 1))
        ax.semilogy(kg[1:kmax], Ek[1:kmax], color=COL[name], lw=2, marker="o", ms=3, label=LABEL[name])
    ax.axvspan(0, 1, color="#efefef", zorder=0)
    ax.text(0.05, 1e-9, "linearly\nunstable", color=INK2, fontsize=8)
    ax.set(xlabel="k", ylabel="E(k)", title="(e) Energy spectrum")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(color=GRID, lw=0.6)

    # (f) rewards
    ax = axs[1, 2]
    names = ["random", "off", "greedy", "opposition", "mpc"]
    R = [out["rewards"][n_] for n_ in names]
    dd = [100 * (runs[n_]["diag"][..., 2].mean() / env.calibration["d_ref"] - 1) for n_ in names]
    bars = ax.bar(range(len(names)), R, color=[COL[n_] for n_ in names], width=0.6,
                  edgecolor="white", lw=2)
    for i, (r_, d_) in enumerate(zip(R, dd)):
        y = r_ + (0.015 if r_ >= 0 else -0.015)
        ax.text(i, y, f"{r_:+.2f}\n(D {d_:+.0f}%)", ha="center",
                va="bottom" if r_ >= 0 else "top", fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(names)), ["Random", "Off", "Greedy\n(full)", "Opposition", "MPC\n(full)"])
    ax.set(ylabel="mean reward per step", title="(f) Baselines (reward 'power')")
    ax.set_ylim(min(R) - 0.15, max(R) + 0.15)
    ax.grid(color=GRID, lw=0.6, axis="y")

    fig.savefig(path, dpi=150)
    return path


if __name__ == "__main__":
    out = run_checks()
    path = make_figure(out, sys.argv[1] if len(sys.argv) > 1 else "validation.png")
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed; figure -> {path}")
    sys.exit(1 if n_fail else 0)
