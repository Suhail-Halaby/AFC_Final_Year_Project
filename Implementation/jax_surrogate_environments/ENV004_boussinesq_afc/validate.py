"""Validation suite for the Peregrine solver and the BoussinesqAFC environment.

    python -m ENV004_boussinesq_afc.validate [figure.png]

Checks
  1. Linear dispersion: eigenvalues of the linearised solver match
     omega = U k +- k / sqrt(1 + k^2/3), with and without a current.
  2. Mass conservation (no sponges, topography + zero-mean actuation).
  3. Solitary wave: travels at c ~ sqrt(1 + a) and keeps its shape.
  4. Hydraulic regimes: the transcritical (wave-shedding) band matches
     hydraulic theory, |F - 1| < sqrt(3 b / 2); outside it the drag is zero.
  5. Statistics converged in dt and in n.
  6. Exact cancellation: a surface pressure p = -b removes the drag.
  7. Sponge layers absorb upstream-running solitary waves (F <= 1).
  8. Baselines: random < off ~ 0 < best_constant.
  9. (if disco_rl is importable) runs through BatchedJittableEnvironment.
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import solver as S
from .baselines import make_baselines, rollout
from .env import BoussinesqAFC, make_topography, DEFAULTS

RESULTS = []


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def flat_grid(n, L, dt, U=0.0, sponge=0.0, b=None):
    b = np.zeros(n) if b is None else b
    return S.make_grid(n, L, dt, b, DEFAULTS["sponge_width"] * L, sponge, frame_speed=U)


def default_grid(n=256, dt=0.2, U=None):
    L = DEFAULTS["length"]
    xg = L * np.arange(n) / n
    b = make_topography(xg, {**DEFAULTS, "n": n})
    return S.make_grid(n, L, dt, b, DEFAULTS["sponge_width"] * L, DEFAULTS["sponge_strength"],
                       frame_speed=DEFAULTS["froude"] if U is None else U), b


def hydraulic_upper_froude(b):
    """Exact shallow-water F_u: flow just critical at the crest, no upstream influence.
    Solves 3/2 F^(2/3) - F^2/2 = 1 - b for F > 1."""
    from scipy.optimize import brentq
    return brentq(lambda F: 1.5 * F ** (2 / 3) - 0.5 * F**2 - (1 - b), 1.0, 3.0)


def run_steady(g, U, T, q=None, p=None):
    """Run from a uniform stream; returns (drag, eta) once per time unit."""
    z = jnp.zeros(g.n)
    q = z if q is None else q
    p = z if p is None else p
    per = int(round(1.0 / g.dt))

    def body(s, _):
        s = jax.lax.fori_loop(0, per, lambda i, v: S.rk4_step(v, U, q, p, g), s)
        return s, (S.drag(s, q, p, g), s[0])
    return jax.lax.scan(body, S.uniform_stream(U, g), None, length=T)[1]


def run_checks():
    out = {}

    # 1. Linear dispersion ----------------------------------------------------
    n, L = 64, 64.0
    z = jnp.zeros(n)
    errs, eig_pts = [], {}
    for U in (0.0, 0.9):
        g = flat_grid(n, L, 0.1, U=U)
        f = lambda v: S.rhs(v.reshape(2, n), U, z, z, g).reshape(-1)
        J = np.asarray(jax.jacfwd(f)(S.uniform_stream(U, g).reshape(-1)), dtype=np.float64)
        ev = np.linalg.eigvals(J)
        m = np.fft.fftfreq(n, 1.0 / n)
        kk = 2 * np.pi * m / L
        resolved = np.abs(m) < n / 3
        wp, wm = S.linear_frequency(kk[resolved], U)
        theory = np.sort(np.concatenate([wp, wm, np.zeros(2 * np.sum(~resolved))]))
        meas = np.sort(ev.imag)
        errs.append(np.max(np.abs(meas - theory)) / np.max(np.abs(theory)))
        errs.append(np.max(np.abs(ev.real)) / np.max(np.abs(theory)))
        eig_pts[U] = (np.abs(kk[resolved]), np.abs(wp), np.abs(wm))
    out["dispersion"] = eig_pts
    check("Linear dispersion relation", max(errs) < 1e-4,
          f"max rel. error of Im(lambda) / Re(lambda): {max(errs):.1e} (U = 0 and 0.9)")

    # 2. Mass conservation --------------------------------------------------------
    env_m = BoussinesqAFC(sponge_strength=0.0, inflow_noise=0.0, actuator_type="mass", bank_runs=2, bank_per_run=1,
                          spinup_time=20.0, snapshot_every=5.0, episode_len=400)
    g = env_m.grid
    s0 = env_m.initial_state(jax.random.PRNGKey(0))

    def mbody(s, rng):
        r1, r2 = jax.random.split(rng)
        s = env_m.step(r2, s, jax.random.randint(r1, (), 0, env_m.num_actions))
        return s, S.mass(s["s"], g)
    _, ms = jax.jit(lambda s: jax.lax.scan(mbody, s, jax.random.split(jax.random.PRNGKey(1), 400)))(s0)
    m0 = float(S.mass(s0["s"], g))
    scale = float(jnp.sum(jnp.abs(s0["s"][0])) * g.dx)
    drift = float(np.max(np.abs(np.asarray(ms) - m0))) / scale
    check("Mass conservation (no sponges, random actuation)", drift < 1e-4,
          f"max |int eta - int eta_0| / int |eta| = {drift:.1e} over 400 time units")

    # 3. Solitary wave ------------------------------------------------------------
    a = 0.1
    n, L = 512, 128.0
    g = flat_grid(n, L, 0.05)
    x = np.asarray(g.x, dtype=np.float64)
    c = np.sqrt(1 + a)
    kap = np.sqrt(3 * a / 4) / np.sqrt(1 + a)
    eta0 = a / np.cosh(kap * (x - 32.0)) ** 2
    s = jnp.asarray(np.stack([eta0, c * eta0 / (1 + eta0)]), jnp.float32)
    step = jax.jit(lambda s, m: jax.lax.fori_loop(0, m, lambda i, v: S.rk4_step(v, 0.0, jnp.zeros(n),
                                                                               jnp.zeros(n), g), s),
                   static_argnums=1)
    snaps, peaks = {}, []
    t_prev = 0.0
    for t in (0.0, 20.0, 40.0, 60.0):
        s = step(s, int(round((t - t_prev) / g.dt)))
        t_prev = t
        e = np.asarray(s[0], dtype=np.float64)
        i = int(np.argmax(e))
        # sub-grid peak by a parabola through 3 points
        y0, y1, y2 = e[i - 1], e[i], e[(i + 1) % n]
        xp = x[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * g.dx
        peaks.append((t, xp, e.max()))
        snaps[t] = e
    ts, xs, amps = map(np.asarray, zip(*peaks))
    speed = np.polyfit(ts[1:], xs[1:], 1)[0]
    out["soliton"] = (x, snaps, a, speed)
    amp_change = abs(amps[-1] - amps[1]) / amps[1]
    check("Solitary wave speed and shape",
          abs(speed - c) / c < 0.01 and amp_change < 0.02,
          f"a = {a}: speed {speed:.4f} vs sqrt(1+a) = {c:.4f} (KdV 1+a/2 = {1 + a / 2:.4f}); "
          f"amplitude change {100 * amp_change:.1f}% from t = 20 to 60")

    # 4. Hydraulic regimes --------------------------------------------------------
    b0 = DEFAULTS["bump_height"]
    L = DEFAULTS["length"]
    g, _ = default_grid()
    Fs = np.round(np.arange(0.60, 1.42, 0.025), 3)
    T = 600
    D, _ = jax.jit(jax.vmap(lambda U: run_steady(g._replace(frame_speed=U), U, T)))(
        jnp.asarray(Fs, jnp.float32))
    D = np.asarray(D)
    Dm, Ds = D[:, T // 2:].mean(1), D[:, T // 2:].std(1)
    out["regimes"] = (Fs, Dm, Ds)
    shed = Dm > 0.05 * Dm.max()
    F_lo, F_hi = Fs[shed].min(), Fs[shed].max()
    th_lo, th_hi = 1 - np.sqrt(1.5 * b0), hydraulic_upper_froude(b0)
    out["band_theory"] = (th_lo, th_hi, 1 + np.sqrt(1.5 * b0))
    far = (Fs < th_lo - 0.05) | (Fs > th_hi + 0.05)
    outside = np.abs(Dm[far]).max() / Dm.max()
    ok = abs(F_lo - th_lo) <= 0.05 and abs(F_hi - th_hi) <= 0.05 and outside < 1e-3
    check("Hydraulic regimes (sub / trans / supercritical)", ok,
          f"b = {b0}: drag > 5% of peak for {F_lo:.3f} <= F <= {F_hi:.3f}; theory {th_lo:.3f} "
          f"(leading order) to {th_hi:.3f} (exact hydraulic); |D| / peak = {outside:.1e} "
          f"more than 0.05 outside the band")

    # 5. Convergence (deterministic runs at the default Froude number) ----------
    F0 = DEFAULTS["froude"]
    def mean_drag(n, dt):
        g, _ = default_grid(n, dt)
        D, _ = jax.jit(lambda: run_steady(g, F0, 600))()
        return float(np.asarray(D)[200:].mean())
    d0 = mean_drag(256, 0.2)
    d_dt = mean_drag(256, 0.1)
    d_n = mean_drag(512, 0.1)
    check("Converged in dt and n", abs(d_dt - d0) / d0 < 0.01 and abs(d_n - d0) / d0 < 0.05,
          f"mean drag at F = {F0}: {d0:.5f} (n=256, dt=0.2), {d_dt:.5f} (dt=0.1), {d_n:.5f} (n=512)")

    # 6. Exact cancellation by p = -b --------------------------------------------
    g, b = default_grid()
    Dp, ep = jax.jit(lambda: run_steady(g, F0, 300, p=-jnp.asarray(b, jnp.float32)))()
    D0, _ = jax.jit(lambda: run_steady(g, F0, 300))()
    ratio = float(np.abs(np.asarray(Dp)[100:]).max() / np.asarray(D0)[100:].mean())
    check("Surface pressure p = -b cancels the obstacle", ratio < 0.01,
          f"max |D| / D_uncontrolled = {ratio:.1e} (surface rides at eta = b, depth stays 1)")

    # 7. Sponge absorption ---------------------------------------------------------
    # A solitary wave runs upstream into the absorbing layer on a flat bed; we
    # measure what is left in the working region afterwards.
    def sponge_residual(U, a, T):
        n, L = DEFAULTS["n"], DEFAULTS["length"]
        g = flat_grid(n, L, 0.2, U=U, sponge=DEFAULTS["sponge_strength"])
        x = np.asarray(g.x, dtype=np.float64)
        c = np.sqrt(1 + a)
        kap = np.sqrt(3 * a / 4) / np.sqrt(1 + a)
        e0 = a / np.cosh(kap * (x - 50.0)) ** 2
        s0 = jnp.asarray(np.stack([e0, U - c * e0 / (1 + e0)]), jnp.float32)
        z = jnp.zeros(n)

        def body(s, _):
            s = jax.lax.fori_loop(0, 5, lambda i, v: S.rk4_step(v, U, z, z, g), s)
            return s, s[0]
        _, E = jax.jit(lambda s: jax.lax.scan(body, s, None, length=T))(s0)
        W = DEFAULTS["sponge_width"] * L
        work = (x > W + 2) & (x < L - W - 2)
        return float(np.abs(np.asarray(E)[T // 2:, work]).max() / a)
    r10 = sponge_residual(1.0, 0.3, 1500)
    r00 = sponge_residual(0.0, 0.2, 300)
    r11 = sponge_residual(1.1, 0.4, 1500)
    out["sponge"] = (r00, r10, r11)
    check("Sponge layers absorb upstream solitary waves (F <= 1)", max(r00, r10) < 0.1,
          f"max |eta| left in the working region / a: {r00:.3f} (still water), {r10:.3f} (F = 1); "
          f"known limit: {r11:.2f} at F = 1.1, where a weakened soliton drifts back out")

    # Environment + baselines ----------------------------------------------------
    t0 = time.time()
    env = BoussinesqAFC()
    cal = env.calibration
    print(f"  env built + calibrated in {time.time() - t0:.1f}s: "
          + ", ".join(f"{k}={v:.4g}" for k, v in cal.items()))
    pols = make_baselines(env)
    runs = {name: rollout(env, pol, batch=64, seed=1,
                          keep_fields=(name in ("off", "best_constant")))
            for name, pol in pols.items()}
    out["env"], out["runs"] = env, runs

    # 8. Baselines ---------------------------------------------------------------
    R = {k: float(v["reward"].mean()) for k, v in runs.items()}
    out["rewards"] = R
    ok = R["random"] < R["off"] < R["best_constant"] and abs(R["off"]) < 0.05 and R["best_constant"] > 0.05
    check("Baselines ordered", ok, ", ".join(f"{k} {v:+.3f}" for k, v in R.items()))

    # 9. disco_rl wrapper ----------------------------------------------------------
    try:
        from .env import make_disco_env, get_config_boussinesq
        denv = make_disco_env(16, get_config_boussinesq(episode_len=20, bank_runs=8, bank_per_run=4))
        st, ts = denv.reset(jax.random.PRNGKey(0))
        stepf = jax.jit(denv.step)
        ends = 0
        for _ in range(45):
            st, ts = stepf(st, jnp.zeros(16, jnp.int32))
            ends += int((ts.step_type == 2).sum())
        acts = jax.random.randint(jax.random.PRNGKey(1), (16,), 0, 81)
        st, ts = stepf(st, acts)
        jax.block_until_ready(ts.reward)
        t0 = time.time()
        for i in range(20):
            st, ts = stepf(st, acts)
        jax.block_until_ready(ts.reward)
        sps = 16 * 20 / (time.time() - t0)
        check("disco_rl BatchedJittableEnvironment", ends == 32 and np.isfinite(ts.reward).all(),
              f"obs {tuple(ts.observation.shape)}, {denv.single_action_spec().maximum + 1} actions, "
              f"{ends} episode ends in 45 steps; ~{sps:,.0f} agent steps/s at batch 16")
    except ImportError as e:
        print(f"[SKIP] disco_rl wrapper ({e})")
    return out


def make_figure(out, path="validation.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COL = dict(off="#257de0", opposition="#f47230", best_constant="#00b894", random="#999999")
    LABEL = dict(off="Uncontrolled", opposition="Opposition", best_constant="Best constant",
                 random="Random")
    div = LinearSegmentedColormap.from_list(
        "bluered", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    env, runs = out["env"], out["runs"]
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.8), constrained_layout=True)
    for a in axs.flat:
        a.set_axisbelow(True)

    # (a) dispersion
    ax = axs[0, 0]
    kk = np.linspace(0, 3.2, 200)
    ax.plot(kk, kk / np.sqrt(1 + kk**2 / 3), color="#257de0", lw=2, label="Peregrine, U = 0")
    ax.plot(kk, np.sqrt(kk * np.tanh(np.maximum(kk, 1e-9))), color=INK2, lw=1.2, ls="--",
            label=r"exact linear theory $\sqrt{k\tanh k}$")
    ax.plot(kk, kk, color=INK2, lw=0.8, ls=":", label="shallow water (no dispersion)")
    k0, wp, _ = out["dispersion"][0.0]
    o = np.argsort(k0)
    ax.plot(k0[o], wp[o], "o", ms=3.5, mfc="white", mec=INK, mew=0.8, label="solver eigenvalues")
    ax.set(xlabel="k h", ylabel=r"$\omega\,\sqrt{h/g}$", title="(a) Linear dispersion relation",
           xlim=(0, 3.2), ylim=(0, 2.2))
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(color=GRID, lw=0.6)

    # (b) solitary wave
    ax = axs[0, 1]
    x, snaps, a, speed = out["soliton"]
    shades = ["#cfe3fb", "#9dc8f7", "#519ced", "#0f4a96"]
    for (t, e), cc in zip(snaps.items(), shades):
        ax.plot(x, e, color=cc, lw=2, label=f"t = {t:g}")
    ax.set(xlabel="x / h", ylabel=r"$\eta / h$", xlim=(15, 110),
           title=f"(b) Solitary wave, a = {a}: speed {speed:.3f} vs " + r"$\sqrt{1+a}$" + f" = {np.sqrt(1 + a):.3f}")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(color=GRID, lw=0.6)

    # (c) regimes
    ax = axs[0, 2]
    Fs, Dm, Ds = out["regimes"]
    lo, hi, hi_lin = out["band_theory"]
    ax.axvspan(lo, hi, color="#efefef", zorder=0)
    ax.text((lo + hi) / 2, Dm.max() * 1.42e3, "transcritical band (hydraulic theory)",
            ha="center", color=INK2, fontsize=8)
    ax.fill_between(Fs, (Dm - Ds) * 1e3, (Dm + Ds) * 1e3, color="#9dc8f7", lw=0)
    ax.plot(Fs, Dm * 1e3, "o-", color="#257de0", ms=3.5, lw=1.5, label="mean drag ± std")
    ax.axvline(env.cfg["froude"], color=INK, lw=0.8, ls=(0, (2, 3)))
    ax.text(env.cfg["froude"] + 0.01, Dm.max() * 0.15e3, "default F", fontsize=8, color=INK)
    ax.set(xlabel="Froude number F = U / $\\sqrt{gh}$", ylabel=r"drag $D\times10^3$",
           title=f"(c) Regimes: wave resistance vs F (b = {env.cfg['bump_height']})",
           ylim=(-0.5, Dm.max() * 1.55e3))
    ax.text(0.62, Dm.max() * 0.4e3, "subcritical:\nsteady,\nno drag", fontsize=8, color=INK2)
    ax.text(1.29, Dm.max() * 0.4e3, "supercritical:\nsteady,\nno drag", fontsize=8, color=INK2)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ax.grid(color=GRID, lw=0.6)

    # (d, e) space-time
    xg = np.asarray(env.grid.x)
    T_show = 300
    tt = np.arange(T_show) * env._ctrl_dt
    vmax = 0.3
    xa = env.actuator_positions
    for ax, name, ttl in ((axs[1, 0], "off", r"(d) $\eta(x,t)$, uncontrolled"),
                          (axs[1, 1], "best_constant", r"(e) $\eta(x,t)$, best constant pressure")):
        im = ax.pcolormesh(xg, tt, runs[name]["eta"][0, :T_show], cmap=div, vmin=-vmax, vmax=vmax,
                           shading="auto", rasterized=True)
        ax.set(xlabel="x / h  (flow →)", ylabel="t", title=ttl)
        for xv in xa:
            ax.axvline(xv, color=INK, lw=0.5, ls=(0, (2, 3)))
        sp = env.cfg["sponge_width"] * env.cfg["length"]
        ax.axvspan(0, sp, color="white", alpha=0.55, lw=0)
        ax.axvspan(env.cfg["length"] - sp, env.cfg["length"], color="white", alpha=0.55, lw=0)
    for ax in axs[1, :2]:
        ax.text(3, tt[-1] * 0.97, "sponge", fontsize=8, color=INK2, va="top")
    cb = fig.colorbar(im, ax=axs[1, :2], shrink=0.85, pad=0.01)
    cb.set_label(r"$\eta / h$  (dotted: actuators; same seed)")

    # (f) baselines
    ax = axs[1, 2]
    names = ["random", "off", "opposition", "best_constant"]
    R = [out["rewards"][k] for k in names]
    drag = [100 * (runs[k]["diag"][..., 0].mean() / env.calibration["d_ref"] - 1) for k in names]
    bars = ax.bar(range(4), R, color=[COL[k] for k in names], width=0.6, edgecolor="white", lw=2)
    for i, (r_, d_) in enumerate(zip(R, drag)):
        ax.text(i, r_ + (0.02 if r_ >= 0 else -0.02), f"{r_:+.2f}\n(drag {d_:+.0f}%)", ha="center",
                va="bottom" if r_ >= 0 else "top", fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(4), [LABEL[k] for k in names])
    ax.set(ylabel="mean reward per step", title="(f) Baseline controllers (64 episodes each)")
    ax.set_ylim(min(R) - 0.2, max(R) + 0.2)
    ax.grid(color=GRID, lw=0.6, axis="y")

    fig.savefig(path, dpi=150)
    return path


if __name__ == "__main__":
    out = run_checks()
    path = make_figure(out, sys.argv[1] if len(sys.argv) > 1 else "validation.png")
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed; figure -> {path}")
    sys.exit(1 if n_fail else 0)
