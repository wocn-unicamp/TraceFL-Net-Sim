#!/usr/bin/env python3
"""
Figures 16-19 - Monte Carlo analysis of per-client training time, processing
capacity and offered load (CNN, beta = 1.0, 20 clients).   Replaces jisa3x_final.py.

Model (same as the network simulation of Section 5.2):
  * demand X_i from params/cnn_beta_1.0.json (Table 3), rejection above U
  * base (single-core) capacity C_i from the selected profile, truncated to [0.20, 1.80]
    GFLOP/s; bimodal profile identical to traces/convert_flops_to_trace.py
  * effective capacity = C_i x S_d (Amdahl, 4 cores; S_FEMNIST = 3.478); --no-amdahl
    reproduces the single-core analysis
  * T_i = X_i / (C_i S_d);  mean round duration = E[max_i T_i]

Corrections with respect to jisa3x_final.py:
  * demand model read from params/cnn_beta_1.0.json (the Table 3 fit)
  * truncation: samples above U are rejected and redrawn (X | X <= U)
  * Amdahl speed-up applied, as in the traces used by the network simulator
  * "Round duration" (was the 99.9th percentile of the pooled client times) is now
    "Client time (99.9th pct.)", and the mean round duration is reported as well
  * "Average load" = clients x update size / mean round duration (same as Tables 5-6);
    the old value (mean over the bins up to the 99.9th pct.) is kept in the CSV
  * model-update size 26.414840 MB (bytes_written in the LEAF traces), not 26.0
  * offered-load histogram vectorised; bin width 0.25 s by default (rounds of ~3 s)

Per profile writes figures/paper/monte_carlo/{time,capacity,load}_<profile>.png and
one row of tables/monte_carlo_summary.csv.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

import fl_common as fc

PROFILES = ["dirac", "gaussian", "exponential", "bimodal", "weibull", "beta", "lognormal"]
FL, FT, FG = 18, 16, 16


def hist_frac(x, bw):
    lo, hi = float(np.min(x)), float(np.max(x))
    if np.isclose(lo, hi):
        lo, hi = lo * 0.95, hi * 1.05
    edges = np.arange(lo, hi + bw, bw)
    c, _ = np.histogram(x, bins=edges)
    return edges, c / c.sum()


def dual_axis(xs, Fn, edges, frac, xlabel, xlim, out, cutoff=None):
    fig, ax1 = plt.subplots(figsize=(7, 5), layout="constrained"); ax2 = ax1.twinx()
    ax1.set_zorder(ax2.get_zorder() + 1); ax1.patch.set_visible(False)   # CDF line above the bars
    if cutoff is not None:
        k = np.searchsorted(xs, cutoff, side="right"); xs, Fn = xs[:k], Fn[:k].copy()
        if Fn.size:
            Fn[-1] = 1.0
    bars = ax2.bar(edges[:-1], frac, width=np.diff(edges), align="edge", alpha=0.35, color="#ff7f0e")
    line, = ax1.step(xs, Fn * 100, where="post", color="#1f77b4", lw=2.0)
    ax1.set_xlabel(xlabel, fontsize=FL); ax1.set_ylabel("Clients (%)", fontsize=FL)
    ax2.set_ylabel("Clients (Histogram)", fontsize=FL)
    ax1.set_xlim(*xlim); ax1.set_ylim(0, 105); ax1.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax1.legend([line, bars], ["Empirical CDF", "Estimated PDF"], loc="lower center",
               bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, fontsize=FG)
    ax1.tick_params(labelsize=FT); ax2.tick_params(labelsize=FT); ax1.grid(True, alpha=0.3)
    fig.savefig(out, dpi=300); plt.close(fig)


def load_matrix(T, t_cut, mbit_per_upload, bin_s):
    """Offered load per bin and replication (Mbps); completion times clipped at t_cut."""
    n, C = T.shape
    Tc = np.minimum(T, t_cut)
    nb = max(int(np.ceil(Tc.max() / bin_s)), 1)
    b = np.minimum((Tc // bin_s).astype(np.int64), nb - 1)
    idx = (np.arange(n, dtype=np.int64)[:, None] * nb + b).ravel()
    counts = np.bincount(idx, minlength=n * nb).reshape(n, nb)
    return np.arange(nb) * bin_s, counts * (mbit_per_upload / bin_s)


def plot_load(left, mean, ci, bin_s, xlim, out, text):
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    x = left + bin_s / 2
    ax.bar(x, mean, width=0.9 * bin_s, alpha=0.8, color="#1f77b4")
    ax.errorbar(x, mean, yerr=ci, fmt="none", capsize=2, color="black")
    ax.set_xlabel("Time (s)", fontsize=FL); ax.set_ylabel("Load (Mbit/s)", fontsize=FL)
    ax.set_ylim(0, 1.35 * float(np.max(mean))); ax.set_xlim(*xlim)
    ax.tick_params(labelsize=FT); ax.grid(True, alpha=0.3)
    ax.text(0.98, 0.97, text, transform=ax.transAxes, ha="right", va="top", fontsize=FG - 2,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85))
    fig.savefig(out, dpi=300); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1_000_000, help="Monte Carlo replications (rounds)")
    ap.add_argument("--clients", type=int, default=20)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--profiles", nargs="*", default=PROFILES)
    ap.add_argument("--no-amdahl", action="store_true", help="single-core capacities (no speed-up)")
    ap.add_argument("--bin-s", type=float, default=None, help="load bin width in s (default 0.25 with Amdahl, 1.0 without)")
    ap.add_argument("--t-max", type=float, default=None, help="time-axis limit in s (default 5.5 with Amdahl, 16 without)")
    ap.add_argument("--seed-flops", type=int, default=123)
    ap.add_argument("--seed-caps", type=int, default=456)
    a = ap.parse_args()

    amdahl = not a.no_amdahl
    S = fc.amdahl_speedup("femnist", amdahl)
    bin_s = a.bin_s or (0.25 if amdahl else 1.0)
    t_max = a.t_max or (5.5 if amdahl else 16.0)   # common time axis (covers p99.9 of Figs. 16-19)
    xlim_time = (0, t_max)
    xlim_cap = (0, 2.0 * S)

    out_dir = fc.ensure_dir(os.path.join(fc.FIG_DIR, "monte_carlo"))
    p = fc.read_params("femnist", a.beta)
    mbit = fc.MODEL_BYTES["femnist"] * 8 / 1e6
    X = fc.sample_demand(p, (a.n, a.clients), np.random.default_rng(a.seed_flops), rule="reject")
    print(f"demand: {p['source']}  U={p['upper_trunc']/1e9:.3f} GFLOP  mean={X.mean()/1e9:.3f} GFLOP  "
          f"n={a.n} x C={a.clients}  Amdahl={'on' if amdahl else 'off'} (S={S:.3f})  bin={bin_s}s")

    rows = []
    for prof in a.profiles:
        caps = fc.sample_effective_capacities(prof, (a.n, a.clients), np.random.default_rng(a.seed_caps),
                                              "femnist", amdahl)
        T = X / (caps * 1e9)
        Tmax = T.max(axis=1)
        pooled = np.sort(T.ravel()); Fn = np.arange(1, pooled.size + 1) / pooled.size
        q999 = float(pooled[min(np.searchsorted(Fn, 0.999), pooled.size - 1)])
        t_ref = 5.0 / S                    # "within 5 s" of the single-core analysis

        e, f = hist_frac(pooled, bin_s / 2)
        dual_axis(pooled, Fn, e, f, "Time (s)", xlim_time, os.path.join(out_dir, f"time_{prof}.png"), cutoff=q999)
        cs = np.sort(caps.ravel()); e, f = hist_frac(cs, 0.025 * S)
        dual_axis(cs, np.arange(1, cs.size + 1) / cs.size, e, f,
                  "Effective capacity (GFLOP/s)" if amdahl else "Capacity (GFLOP/s)", xlim_cap,
                  os.path.join(out_dir, f"capacity_{prof}.png"))
        del cs

        left, L = load_matrix(T, q999, mbit, bin_s)
        mean = L.mean(axis=0); ci = 1.96 * L.std(axis=0, ddof=1) / np.sqrt(L.shape[0])
        peak = float(mean.max())
        avg = a.clients * mbit / float(Tmax.mean())          # same definition as Tables 5-6
        avg_bins = float(mean.mean())
        txt = (f"Peak load = {peak:.1f} Mbps\nAverage load = {avg:.1f} Mbps\n"
               f"Mean round duration = {Tmax.mean():.2f} s\n"
               f"Client time (99.9th pct.) = {q999:.2f} s")
        plot_load(left, mean, ci, bin_s, xlim_time, os.path.join(out_dir, f"load_{prof}.png"), txt)
        del L

        row = dict(profile=prof, clients=a.clients, beta=a.beta, n=a.n, amdahl=amdahl, speedup=S,
                   bin_s=bin_s, mean_client_time_s=float(T.mean()),
                   t_ref_s=t_ref, share_clients_le_t_ref=float((pooled <= t_ref).mean()),
                   p90_client_time_s=float(pooled[int(0.9 * (pooled.size - 1))]),
                   p999_client_time_s=q999, E_round_s=float(Tmax.mean()), median_round_s=float(np.median(Tmax)),
                   p95_round_s=float(np.quantile(Tmax, 0.95)), peak_load_mbps=peak,
                   avg_load_mbps=avg, avg_load_mbps_over_bins_old=avg_bins)
        rows.append(row)
        print(f"[{prof:11s}] mean round={row['E_round_s']:.2f}s  p99.9 client={q999:.2f}s  "
              f"{100*row['share_clients_le_t_ref']:.1f}% clients <= {t_ref:.2f}s  "
              f"peak={peak:.0f} Mbps  avg={avg:.0f} Mbps", flush=True)
        del T, Tmax, pooled, Fn, caps

    fc.ensure_dir(fc.TAB_DIR)
    out = os.path.join(fc.TAB_DIR, "monte_carlo_summary.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[ok] {out}  figures in {out_dir}")


if __name__ == "__main__":
    main()
