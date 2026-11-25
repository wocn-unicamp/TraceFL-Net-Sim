#!/usr/bin/env python3
"""
Table 3 - three-component shifted log-normal mixture fit of the per-round FLOP
demand (CNN, FEMNIST).   Replaces jisa2x_calculate_fit_plot_all.py / teste1.py.

Fitting procedure (unchanged from the version that produced Table 3):
  * grid of 60 common shifts loc < 0 below min(x)
  * for each loc: 3-component Gaussian mixture on ln(x - loc)
    (diag covariance, n_init=25, reg_covar=1e-3, random_state=42),
    solutions with any sigma < 0.02 discarded (anti-spike)
  * pick the loc minimising the composite CDF loss
        1.0*SSE + 0.6*KS + 0.35*tail-MSE(F>=0.95) + quantile penalty (q50, q90)

Changes with respect to the old script:
  * LEAF sys files are read WITHOUT header (the old script dropped the first sample)
  * one fit per beta, written once to params/cnn_beta_<beta>.json and read by
    every figure / Monte Carlo script (no more divergent fits)
  * upper truncation point U: default = observed maximum of the fitted trace
    (same rule as Table 2); --upper-rule q984 restores the old 98.4 % model quantile
  * KS reported for the untruncated and the truncated law

Traces: fedavg_c_50 for beta = 1.0, minibatch_c_20_mb_<beta> otherwise.
Writes: params/cnn_beta_<beta>.json, tables/cnn_mixture_fit.csv,
        figures/paper/fit_validation/cnn_beta_<beta>.png
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

import fl_common as fc

RANDOM_STATE = 42
N_INIT, REG_COVAR, SIGMA_MIN = 25, 1e-3, 0.02
W_SSE, W_KS, W_TAIL, TAIL_GATE = 1.0, 0.6, 0.35, 0.95
QUANT_PEN = [(0.50, 0.2), (0.90, 0.6)]
XLIM_MAX = 5e9


def inv_cdf(F_target, w, mu, sigma, loc, data_max, tol=1e-6, maxit=100):
    lo = float(max(loc + 1e-9, 0.0)); hi = float(max(data_max, XLIM_MAX))
    for _ in range(60):
        if fc.mixture_cdf([hi], w, mu, sigma, loc)[0] >= F_target:
            break
        hi *= 1.5
        if hi > 1e13:
            return None
    for _ in range(maxit):
        mid = 0.5 * (lo + hi); Fm = fc.mixture_cdf([mid], w, mu, sigma, loc)[0]
        if abs(Fm - F_target) <= tol * max(1.0, F_target):
            return mid
        lo, hi = (mid, hi) if Fm < F_target else (lo, mid)
    return 0.5 * (lo + hi)


def composite_loss(xs, ys, w, mu, sigma, loc):
    yh = fc.mixture_cdf(xs, w, mu, sigma, loc)
    sse = np.mean((yh - ys) ** 2); ks = np.max(np.abs(yh - ys))
    t = ys >= TAIL_GATE
    tail = np.mean((yh[t] - ys[t]) ** 2) if t.any() else 0.0
    qpen = 0.0
    for q, wq in QUANT_PEN:
        xe = float(np.quantile(xs, q)); xm = inv_cdf(q, w, mu, sigma, loc, float(xs[-1]))
        if xm is not None and np.isfinite(xm):
            qpen += wq * ((xm - xe) / max(xe, 1.0)) ** 2
    return W_SSE * sse + W_KS * ks + W_TAIL * tail + qpen


def loc_grid(v, n=60, widen=3.0, eps=0.01):
    vmin, vmax = float(v.min()), float(v.max()); span = max(vmax - vmin, 1.0)
    g = np.linspace(vmin - widen * span, vmin - eps * span, n)
    return g[g < vmin - 0.05 * span]


def fit_mixture(v):
    xs = np.sort(v); ys = np.arange(1, xs.size + 1) / xs.size
    best = None
    for loc in loc_grid(v):
        if loc >= 0 or loc > 0.8 * v.min():
            continue
        ylog = np.log(v - loc).reshape(-1, 1)
        try:
            g = GaussianMixture(n_components=3, covariance_type="diag", random_state=RANDOM_STATE,
                                n_init=N_INIT, reg_covar=REG_COVAR).fit(ylog)
        except Exception:
            continue
        w, mu, sg = g.weights_.ravel(), g.means_.ravel(), np.sqrt(g.covariances_.ravel())
        if np.any(sg < SIGMA_MIN):
            continue
        L = composite_loss(xs, ys, w, mu, sg, loc)
        if best is None or L < best["loss"]:
            best = dict(loc=float(loc), w=w, mu_log=mu, sigma_log=sg, loss=float(L), bic=float(g.bic(ylog)))
    if best is None:
        raise RuntimeError("no valid mixture found")
    return best


def plot_validation(v, p, out):
    import matplotlib.pyplot as plt
    xs = np.sort(v); ys = np.arange(1, xs.size + 1) / xs.size
    g = np.linspace(xs[0], xs[-1] * 1.05, 1500)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200, layout="constrained")
    ax.step(xs / 1e9, ys * 100, where="post", lw=1.8, label="Empirical CDF")
    ax.plot(g / 1e9, fc.model_cdf(g, p, truncated=False) * 100, ":", lw=1.8, label="Model CDF")
    ax.plot(g / 1e9, fc.model_cdf(g, p, truncated=True) * 100, "--", lw=1.8, label="Model CDF (truncated)")
    ax.axvline(p["upper_trunc"] / 1e9, color="0.3", lw=1, ls=":")
    ax.set_xlabel("Computational demand (GFLOP/round)"); ax.set_ylabel("Clients (%)")
    ax.set_title(f"CNN beta={p['beta']}  KS={p['ks']:.3f}  KS_trunc={p['ks_truncated']:.3f}")
    ax.set_ylim(0, 100); ax.grid(alpha=0.3); ax.legend(loc="lower right")
    fig.savefig(out); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sys-dir", default=fc.SYS_DIR)
    ap.add_argument("--upper-rule", choices=["max", "q984"], default="max")
    ap.add_argument("--betas", type=float, nargs="*", default=fc.BETAS)
    a = ap.parse_args()

    out_fig = fc.ensure_dir(os.path.join(fc.FIG_DIR, "fit_validation"))
    rows = []
    for b in a.betas:
        path = fc.sys_trace_path("femnist", b, sys_dir=a.sys_dir)
        v = fc.load_flops(path)
        t0 = time.time()
        best = fit_mixture(v)
        p = dict(dataset="femnist", model="shifted_lognormal_mixture_k3", beta=b,
                 source=os.path.basename(path), n=int(v.size), loc=best["loc"],
                 w=best["w"], mu_log=best["mu_log"], sigma_log=best["sigma_log"],
                 fit_loss=best["loss"], bic=best["bic"])
        if a.upper_rule == "max":
            p["upper_trunc"] = float(v.max()); p["upper_rule"] = "observed maximum of the fitted trace"
        else:
            p["upper_trunc"] = float(fc.mixture_quantile(0.984, p["w"], p["mu_log"], p["sigma_log"], p["loc"]))
            p["upper_rule"] = "98.4% quantile of the fitted mixture"
        p["ks"] = fc.ks_statistic(v, p=p, truncated=False)
        p["ks_truncated"] = fc.ks_statistic(v, p=p, truncated=True)
        p["tail_mass_above_U"] = float(1 - fc.model_cdf([p["upper_trunc"]], p, truncated=False)[0])
        p["emp_mean"] = float(v.mean())
        fc.write_params(fc.params_path("femnist", b), p)
        plot_validation(v, p, os.path.join(out_fig, f"cnn_beta_{b}.png"))
        r = dict(beta=b, loc=p["loc"])
        for j in range(3):
            r.update({f"w{j+1}": p["w"][j], f"mu{j+1}_log": p["mu_log"][j], f"sigma{j+1}_log": p["sigma_log"][j]})
        r.update(KS=p["ks"], KS_truncated=p["ks_truncated"], upper_trunc_GFLOP=p["upper_trunc"] / 1e9,
                 P_X_above_U=p["tail_mass_above_U"], n=p["n"], source=p["source"])
        rows.append(r)
        print(f"[beta={b}] {p['source']}  n={p['n']}  loc={p['loc']:.3e}  KS={p['ks']:.3f}  "
              f"U={p['upper_trunc']/1e9:.3f} GFLOP  ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    fc.ensure_dir(fc.TAB_DIR)
    out = os.path.join(fc.TAB_DIR, "cnn_mixture_fit.csv")
    df.to_csv(out, index=False)
    with pd.option_context("display.float_format", "{:.4g}".format, "display.width", 250):
        print(df.drop(columns="source").to_string(index=False))
    print(f"\n[ok] {out}  and params/cnn_beta_*.json")


if __name__ == "__main__":
    main()
