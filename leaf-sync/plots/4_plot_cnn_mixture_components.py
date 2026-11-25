#!/usr/bin/env python3
"""
Figure 6 - per-round computational demand of the CNN (beta = 1.0):
  (a) empirical distribution (smoothed histogram + ECDF)
  (b) fitted shifted log-normal mixture (k = 3): samples coloured by component,
      total PDF and model CDF.
Replaces the plotting part of jisa2_single_final.py.  The model is read from
params/cnn_beta_1.0.json (the same fit reported in Table 3 and used by the
Monte Carlo analysis); samples follow the truncated law (rejection above U).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter

import fl_common as fc

BINS, SMOOTH = 64, 7
FONT = 18


def _style(ax_cdf, ax_pdf, xlim):
    ax_cdf.set_xlabel("Computational demand (GFLOP/round)", fontsize=FONT)
    ax_cdf.set_ylabel("CDF Clients (%)", fontsize=FONT)
    ax_pdf.set_ylabel("Clients (Histogram)", fontsize=FONT)
    ax_cdf.set_ylim(0, 1); ax_cdf.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(round(y*100))}"))
    for ax in (ax_cdf, ax_pdf):
        ax.set_xlim(*xlim); ax.tick_params(labelsize=FONT)
    ax_cdf.xaxis.set_major_locator(FixedLocator(np.arange(np.ceil(xlim[0]), xlim[1] + 1e-9, 1.0)))
    ax_cdf.grid(True, alpha=0.3)


def panel_empirical(v_g, out, xlim):
    dens, edges = np.histogram(v_g, bins=BINS, density=True)
    dens = np.convolve(dens, np.ones(SMOOTH) / SMOOTH, mode="same")
    w = np.diff(edges); frac = dens * w; frac /= frac.sum()
    fig, ax_cdf = plt.subplots(figsize=(8, 5), dpi=300, layout="constrained"); ax_pdf = ax_cdf.twinx()
    ax_pdf.bar(edges[:-1], frac, width=w, align="edge", alpha=0.85, edgecolor="none")
    l1, = ax_pdf.step(edges, np.r_[frac, frac[-1]], where="post", lw=2, ls=(0, (1, 1)), color="k", label="Estimated PDF")
    xs = np.sort(v_g); ys = np.arange(1, xs.size + 1) / xs.size
    ax_cdf.step(xs, ys, where="post", lw=3, color="1.0", zorder=3)
    l2, = ax_cdf.step(xs, ys, where="post", lw=2, ls=(0, (4, 2)), color="0.15", zorder=6, label="Empirical CDF")
    _style(ax_cdf, ax_pdf, xlim)
    ax_cdf.legend([l2, l1], ["Empirical CDF", "Estimated PDF"], loc="center right", fontsize=FONT - 4)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig); print("[ok]", out)


def panel_model(p, n, seed, out, xlim):
    rng = np.random.default_rng(seed)
    x, comp = fc.sample_demand(p, n, rng, rule="reject", return_component=True)
    x_g = x / 1e9
    edges = np.histogram_bin_edges(x_g, bins=BINS); w = np.diff(edges)
    fig, ax_cdf = plt.subplots(figsize=(8, 5), dpi=300, layout="constrained"); ax_pdf = ax_cdf.twinx()
    bottom = np.zeros(len(w)); handles, labels = [], []
    # Component k+1 = k-th smallest mu_log (light, medium, heavy), the order used in Table 3
    order = np.argsort(np.asarray(p["mu_log"], float))
    for k, (j, c) in enumerate(zip(order, ["C0", "C1", "C2"])):
        cnt, _ = np.histogram(x_g[comp == j], bins=edges); frac = cnt / x_g.size
        h = ax_pdf.bar(edges[:-1], frac, width=w, align="edge", bottom=bottom, color=c, alpha=0.6, edgecolor="none")
        handles.append(h[0]); labels.append(f"Component {k+1}"); bottom += frac
    l1, = ax_pdf.step(edges, np.r_[bottom, bottom[-1]], where="post", lw=2, ls=(0, (1, 1)), color="k", alpha=0.7)
    g = np.linspace(xlim[0] * 1e9, xlim[1] * 1e9, 1500)
    F = fc.model_cdf(g, p, truncated=True)
    ax_cdf.plot(g / 1e9, F, lw=3, color="1.0")
    l2, = ax_cdf.plot(g / 1e9, F, lw=2, ls=(0, (4, 2)), color="0.15")
    _style(ax_cdf, ax_pdf, xlim)
    ax_cdf.legend(handles + [l1, l2], labels + ["Model PDF", "Model CDF"], loc="center right", fontsize=FONT - 5)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig); print("[ok]", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=200_000, help="model samples for panel (b)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    p = fc.read_params("femnist", a.beta)
    v_g = fc.load_flops(os.path.join(fc.SYS_DIR, p["source"])) / 1e9
    xlim = (1.0, 5.5)
    fc.ensure_dir(fc.FIG_DIR)
    panel_empirical(v_g, os.path.join(fc.FIG_DIR, "cnn_demand_empirical.png"), xlim)
    panel_model(p, a.n, a.seed, os.path.join(fc.FIG_DIR, "cnn_demand_mixture.png"), xlim)


if __name__ == "__main__":
    main()
