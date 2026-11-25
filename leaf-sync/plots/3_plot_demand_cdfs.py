#!/usr/bin/env python3
"""
Figures 5 and 7 - empirical vs fitted CDF of the per-round computational demand
for every mini-batch fraction.  Replaces the plot_combined_ecdf part of jisa2y_final.py.

  Fig. 5: LSTM (params/lstm_beta_*.json, Table 2)
  Fig. 7: CNN  (params/cnn_beta_*.json,  Table 3)

The model curve is the TRUNCATED CDF F(x)/F(U), i.e. the law actually sampled by
Algorithms 1-2 and the Monte Carlo analysis (use --untruncated to draw F(x)).
Requires: 1_fit_lstm_lognormal.py and 2_fit_cnn_lognormal_mixture.py.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

import fl_common as fc


def plot(dataset, out_png, truncated, xmax):
    colors = plt.get_cmap("Set2").colors
    fig, ax = plt.subplots(figsize=(13, 5.8), dpi=300)
    handles = []
    for i, b in enumerate(fc.BETAS):
        p = fc.read_params(dataset, b)
        x = np.sort(fc.load_flops(os.path.join(fc.SYS_DIR, p["source"])))
        y = np.arange(1, x.size + 1) / x.size * 100
        g = np.linspace(max(p["loc"], 0) + 1, x[-1] * 1.02, 1500)
        c = colors[i % len(colors)]
        ax.step(x / 1e9, y, where="post", lw=2.0, color=c, alpha=0.9)
        ax.plot(g / 1e9, fc.model_cdf(g, p, truncated=truncated) * 100, lw=1.8, ls="--", color=c, alpha=0.9)
        handles.append(Line2D([0], [0], color=c, lw=2.8, label=f"Batch {b}"))

    ax.set_xlabel("Computational demand (GFLOP/round)", fontsize=15, labelpad=6)
    ax.set_ylabel("Clients (%)", fontsize=15, labelpad=6)
    ax.tick_params(axis="x", labelsize=13); ax.tick_params(axis="y", labelsize=15)
    ax.set_ylim(0, 100); ax.set_xlim(0, xmax)
    step = 1.0 if xmax <= 10 else 5.0
    ax.xaxis.set_major_locator(FixedLocator(np.arange(0, xmax + 1e-9, step)))
    ax.grid(True, alpha=0.3)
    style = [Line2D([0], [0], color="black", lw=2.0, ls="-", label="Empirical CDF"),
             Line2D([0], [0], color="black", lw=2.0, ls="--",
                    label="Model CDF (truncated)" if truncated else "Model CDF")]
    leg = ax.legend(handles=style, title="Curve Type", title_fontsize=13, fontsize=12, loc="lower right",
                    bbox_to_anchor=(0.98, 0.60), frameon=True, edgecolor="0.6")
    ax.add_artist(leg)
    ax.legend(handles=handles, title="Configuration", title_fontsize=13, fontsize=12, loc="lower right",
              bbox_to_anchor=(0.98, 0.0), frameon=True, edgecolor="0.6")
    fig.savefig(out_png, bbox_inches="tight"); plt.close(fig)
    print("[ok]", out_png)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--untruncated", action="store_true")
    a = ap.parse_args()
    fc.ensure_dir(fc.FIG_DIR)
    plot("shakespeare", os.path.join(fc.FIG_DIR, "lstm_demand_cdf.png"), not a.untruncated, xmax=45)
    plot("femnist", os.path.join(fc.FIG_DIR, "cnn_demand_cdf.png"), not a.untruncated, xmax=5.5)


if __name__ == "__main__":
    main()
