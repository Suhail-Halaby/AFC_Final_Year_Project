"""Validation suite for the Burgers solver and the BurgersAFC environment.

    python -m burgers_afc.validate            # checks + validation.png

Checks
  1. Cole-Hopf: matches the exact viscous solution from u0 = sin x through
     shock formation.
  2. Detailed conservation: sum_k T(k) = 0 (dealiasing working).
  3. Energy budget: E(T) - E(0) = int (P_in + P_act - eps) dt, under control.
  4. Time-step convergence of the calibrated statistics.
  5. Shock spectrum: E(k) ~ k^-2 over the inertial band.
  6. Baselines ordered random < off ~ 0 < opposition < oracle.
  7. (if disco_rl is importable) runs through BatchedJittableEnvironment.
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from burgers_afc import solver as S
from burgers_afc.baselines import make_baselines, rollout
from burgers_afc.env import BurgersAFC

RESULTS = []


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def cole_hopf_exact(x, t, nu, ny=40001):
    """Hopf-Cole integral for u0 = sin x (infinite-line form, valid for periodic u0)."""
    y = np.linspace(-3 * np.pi, 5 * np.pi, ny)[None, :]
    X = x[:, None]
    w = -((1 - np.cos(y)) + (X - y) ** 2 / (2 * t)) / (2 * nu)
    w -= w.max(axis=1, keepdims=True)
    p = np.exp(w)
    return np.sum(p * (X - y), axis=1) / (t * np.sum(p, axis=1))


def run_checks():
    out = {}

    # 1. Cole-Hopf ---------------------------------------------------------
    nu, n, dt = 0.05, 128, 0.005
    g = S.make_grid(n, nu, dt)
    x = np.asarray(g.x, dtype=np.float64)
    u_hat = S.to_spectral(jnp.sin(g.x), g)
    zero = jnp.zeros_like(u_hat)
    adv = jax.jit(lambda u, m: jax.lax.fori_loop(0, m, lambda i, v: S.etdrk4_step(v, zero, g), u),
                  static_argnums=1)
    snaps, errs, t_prev = {}, [], 0.0
    for t in (0.5, 1.0, 2.0):
        u_hat = adv(u_hat, int(round((t - t_prev) / dt)))
        t_prev = t
        u_num = np.asarray(S.to_physical(u_hat, g))
        u_ex = cole_hopf_exact(x, t, nu)
        snaps[t] = (u_num, u_ex)
        errs.append(np.linalg.norm(u_num - u_ex) / np.linalg.norm(u_ex))
    out["cole_hopf"] = (x, snaps)
    check("Cole-Hopf exact solution", max(errs) < 1e-3,
          f"rel. L2 error {', '.join(f'{e:.1e}' for e in errs)} at t = 0.5, 1, 2 (nu={nu}, n={n})")

    # 2. Detailed conservation -------------------------------------------
    T = np.asarray(S.transfer_spectrum(u_hat, g))
    check("sum_k T(k) = 0", abs(T.sum()) < 1e-5 * np.abs(T).max(),
          f"|sum T| / max|T| = {abs(T.sum()) / np.abs(T).max():.1e}")

    # Environment + baselines ------------------------------------------
    t0 = time.time()
    env = BurgersAFC()
    cal = env.calibration
    print(f"  env built + calibrated in {time.time() - t0:.1f}s: "
          + ", ".join(f"{k}={v:.3f}" for k, v in cal.items()))
    pols = make_baselines(env)
    runs = {name: rollout(env, pol, batch=64, seed=1, keep_fields=(name in ("off", "opposition")))
            for name, pol in pols.items()}
    out["env"], out["runs"] = env, runs

    # 3. Energy budget under control -------------------------------------
    r = runs["opposition"]
    dE = r["E_end"][:, -1] - r["E_start"]
    integral = env._ctrl_dt * (r["diag"][..., 0] + r["diag"][..., 1] - r["diag"][..., 2]).sum(1)
    scale = env._ctrl_dt * r["diag"][..., 2].sum(1)  # total energy dissipated
    rel = np.abs(dE - integral) / scale
    check("Energy budget closes (controlled)", rel.max() < 0.01,
          f"|dE - int(P_in+P_act-eps)dt| / int(eps)dt: mean {rel.mean():.1e}, max {rel.max():.1e}")
    check("Steady state: <P_in> = <eps> (uncontrolled)",
          abs(cal["p_ref"] - cal["eps_ref"]) / cal["eps_ref"] < 0.02,
          f"P_ref={cal['p_ref']:.3f}, eps_ref={cal['eps_ref']:.3f}")

    # 4. Time-step convergence -------------------------------------------
    env_fine = BurgersAFC(dt=env.cfg["dt"] / 2, substeps=2 * env.cfg["substeps"])
    dev = max(abs(env_fine.calibration[k] - cal[k]) / cal[k] for k in ("p_ref", "eps_ref", "e_ref"))
    check("dt convergence of statistics", dev < 0.01, f"max rel. change at dt/2: {dev:.1e}")

    # 5. Spectrum slope ---------------------------------------------------
    # The k^-2 range needs k << 1/shock width. At the default nu=0.05 that
    # range is short (k < ~6), so test the law at higher Re (nu=0.01, n=512).
    env_hi = BurgersAFC(n=512, nu=0.01, dt=0.0025, substeps=40, bank_runs=8, bank_per_run=8)
    k_hi = np.asarray(env_hi.grid.k)
    Ek_hi = np.mean([np.asarray(S.energy_spectrum(u, env_hi.grid)) for u in env_hi._bank_u], 0)
    band = (k_hi >= 4) & (k_hi <= 25)
    slope = np.polyfit(np.log(k_hi[band]), np.log(Ek_hi[band]), 1)[0]
    out["slope"], out["Ek_hi"], out["k_hi"] = slope, Ek_hi, k_hi
    out["kmax_hi"] = int(np.asarray(env_hi.grid.mask).sum()) - 1
    check("Shock spectrum E(k) ~ k^-2 (nu=0.01, n=512)", -2.25 < slope < -1.75,
          f"fitted slope {slope:.2f} on 4 <= k <= 25")

    # 6. Baseline ordering ------------------------------------------------
    R = {n_: float(v["reward"].mean()) for n_, v in runs.items()}
    out["rewards"] = R
    # 64-episode means carry ~0.03 statistical noise (slow large-scale fluctuations)
    ok = R["random"] < R["off"] < R["opposition"] < R["oracle"] and abs(R["off"]) < 0.05
    check("Baselines ordered", ok, ", ".join(f"{n_} {v:+.3f}" for n_, v in R.items()))

    # 7. disco_rl wrapper ---------------------------------------------------
    try:
        from burgers_afc.env import make_disco_env, get_config_burgers
        denv = make_disco_env(16, get_config_burgers(episode_len=20))
        st, ts = denv.reset(jax.random.PRNGKey(0))
        step = jax.jit(denv.step)
        ends = 0
        for i in range(45):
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
    COL = dict(off="#257de0", opposition="#f47230", oracle="#00b894", random="#999999")
    LABEL = dict(off="Uncontrolled", opposition="Opposition", oracle="Oracle", random="Random")
    div = LinearSegmentedColormap.from_list(
        "bluered", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    env, runs = out["env"], out["runs"]
    k = np.asarray(env.grid.k)
    kmax = int(np.sum(np.asarray(env.grid.mask))) - 1

    fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)
    for a in axs.flat:
        a.set_axisbelow(True)

    # (a) Cole-Hopf
    ax = axs[0, 0]
    x, snaps = out["cole_hopf"]
    shades = ["#9dc8f7", "#519ced", "#0f4a96"]
    for (t, (un, ue)), c in zip(snaps.items(), shades):
        ax.plot(x, ue, color=c, lw=2, label=f"exact, t={t:g}")
        ax.plot(x[::3], un[::3], "o", ms=3.5, mfc="white", mec=INK, mew=0.8)
    ax.plot([], [], "o", ms=3.5, mfc="white", mec=INK, mew=0.8, label="solver (every 3rd pt)")
    ax.set(xlabel="x", ylabel="u", title="(a) Solver vs exact Cole–Hopf solution")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(color=GRID, lw=0.6)

    # (b, c) space-time
    T_show = 100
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
    cb = fig.colorbar(im, ax=axs[0, 1:], shrink=0.85, pad=0.01)
    cb.set_label("u  (dotted lines: actuators; same forcing seed in both)")

    # (d) spectrum
    ax = axs[1, 0]
    for name in ("off", "opposition", "oracle"):
        Ek = runs[name]["E_k"].mean(axis=(0, 1))
        ax.loglog(k[1:kmax], Ek[1:kmax], color=COL[name], lw=2, label=LABEL[name])
    kh, Eh, kmh = out["k_hi"], out["Ek_hi"], out["kmax_hi"]
    ax.loglog(kh[1:kmh], Eh[1:kmh], color=INK2, lw=1.2,
              label=r"Uncontrolled, $\nu$=0.01, n=512")
    Ek0 = runs["off"]["E_k"].mean(axis=(0, 1))
    kr = np.array([3, 40.0])
    ax.loglog(kr, 3 * Eh[10] * (kr / 10) ** -2, color=INK2, lw=1, ls="--")
    ax.text(42, 3 * Eh[10] * (42 / 10) ** -2, r"$k^{-2}$", color=INK2, va="center")
    ax.axvspan(1, env.cfg["forcing_kmax"], color="#efefef", zorder=0)
    ax.text(1.1, 3e-3, "forcing\nband", color=INK2, fontsize=8)
    ax.set(xlabel="k", ylabel="E(k)", title=r"(d) Energy spectrum (env default $\nu$=0.05)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(color=GRID, lw=0.6, which="major")

    # (e) flux
    ax = axs[1, 1]
    eps0 = env.calibration["eps_ref"]
    for name in ("off", "opposition", "oracle"):
        Pi = runs[name]["Pi_k"].mean(axis=(0, 1))
        ax.semilogx(k[1:kmax], Pi[1:kmax] / eps0, color=COL[name], lw=2, label=LABEL[name])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvspan(1, env.cfg["forcing_kmax"], color="#efefef", zorder=0)
    ax.set(xlabel="k", ylabel=r"$\Pi(k)\,/\,\varepsilon_{\rm uncontrolled}$",
           title="(e) Energy flux through k (> 0 = forward)")
    ax.set_xlabel("k   (low Re: forcing and dissipation ranges overlap, so no flat plateau)")
    ax.legend(fontsize=8)
    ax.grid(color=GRID, lw=0.6)

    # (f) reward per policy
    ax = axs[1, 2]
    names = ["random", "off", "opposition", "oracle"]
    R = [out["rewards"][n_] for n_ in names]
    drag = [100 * (runs[n_]["diag"][..., 0].mean() / env.calibration["p_ref"] - 1) for n_ in names]
    bars = ax.bar(range(4), R, color=[COL[n_] for n_ in names], width=0.6, edgecolor="white", lw=2)
    for i, (b, r_, d_) in enumerate(zip(bars, R, drag)):
        y = r_ + (0.012 if r_ >= 0 else -0.012)
        ax.text(i, y, f"{r_:+.2f}\n(drag {d_:+.0f}%)", ha="center",
                va="bottom" if r_ >= 0 else "top", fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(4), [LABEL[n_] for n_ in names])
    ax.set(ylabel="mean reward per step", title="(f) Baseline controllers (64 episodes each)")
    ax.set_ylim(min(R) - 0.12, max(R) + 0.12)
    ax.grid(color=GRID, lw=0.6, axis="y")

    fig.savefig(path, dpi=150)
    return path


if __name__ == "__main__":
    out = run_checks()
    path = make_figure(out, sys.argv[1] if len(sys.argv) > 1 else "validation.png")
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed; figure -> {path}")
    sys.exit(1 if n_fail else 0)
