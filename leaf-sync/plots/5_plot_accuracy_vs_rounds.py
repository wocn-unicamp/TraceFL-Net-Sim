#!/usr/bin/env python3
"""
Figures 9 and 10 - test accuracy vs. rounds (unweighted mean over test clients).
Replaces jisa1_plot_acc_loss_vs_rounds_final.py.

  cnn_fedavg_clients   CNN,  FedAvg,     clients in {50, 30, 20, 10, 5, 3}
  cnn_minibatch_c20    CNN,  mini-batch, 20 clients, beta in {0.9, 0.8, 0.6, 0.5, 0.4, 0.2}
  cnn_minibatch_c30    same with 30 clients (previous Table 5 configuration, reference only)
  lstm_fedavg_clients  LSTM, FedAvg,     clients in {3, 4, 5, 8, 10, 20}
  lstm_minibatch_c10   LSTM, mini-batch, 10 clients, beta in {0.9, 0.8, 0.6, 0.5, 0.4, 0.2}

Stat files are searched in fl_common.STAT_DIRS (results_backup/stat first) or in
--stat-dir.  The file used for every curve is printed, so the provenance of each
figure is explicit.  A dotted line marks the target accuracy of Tables 5-6
(fl_common.TARGETS: 65 % CNN, 45 % LSTM; --cnn-target / --lstm-target override it).
"""
import argparse
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import fl_common as fc

BETAS_MB = [0.9, 0.8, 0.6, 0.5, 0.4, 0.2]
GROUPS = [
    # name, dataset, [(beta, clients, label)], xlim, ylim, xstep, ystep, target
    ("cnn_fedavg_clients", "femnist", [(1.0, c, f"{c} Clients") for c in (50, 30, 20, 10, 5, 3)],
     (20, 500), (5, 80), 100, 10, fc.TARGETS["femnist"]),
    ("cnn_minibatch_c20", "femnist", [(b, 20, f"Minibatch = {b}") for b in BETAS_MB],
     (20, 500), (5, 80), 100, 10, fc.TARGETS["femnist"]),
    ("cnn_minibatch_c30", "femnist", [(b, 30, f"Minibatch = {b}") for b in BETAS_MB],
     (20, 500), (5, 80), 100, 10, fc.TARGETS["femnist"]),
    ("lstm_fedavg_clients", "shakespeare", [(1.0, c, f"{c} Clients") for c in (3, 4, 5, 8, 10, 20)],
     (0, 50), (15, 55), 5, 5, fc.TARGETS["shakespeare"]),
    ("lstm_minibatch_c10", "shakespeare", [(b, 10, f"Minibatch = {b}") for b in BETAS_MB],
     (0, 50), (15, 55), 5, 5, fc.TARGETS["shakespeare"]),
]

plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
                     "legend.fontsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stat-dir", action="append", help="directory with stat_metrics_*.csv (repeatable)")
    ap.add_argument("--no-target-line", action="store_true")
    ap.add_argument("--cnn-target", type=float, default=None,
                    help="dotted line of Fig. 9 (default: fl_common.TARGETS)")
    ap.add_argument("--lstm-target", type=float, default=None,
                    help="dotted line of Fig. 10 (default: fl_common.TARGETS)")
    a = ap.parse_args()
    dirs = a.stat_dir or fc.STAT_DIRS
    fc.ensure_dir(fc.FIG_DIR)

    for name, ds, curves, xlim, ylim, xs, ys, target in GROUPS:
        override = {"femnist": a.cnn_target, "shakespeare": a.lstm_target}.get(ds)
        if override is not None:
            target = override
        fig, ax = plt.subplots(figsize=(7, 6))
        n = 0
        print(f"\n== {name}")
        for beta, clients, label in curves:
            f = fc.stat_path(ds, beta, clients, dirs)
            if f is None:
                print(f"   [missing] {ds} beta={beta} clients={clients}")
                continue
            acc = fc.accuracy_curve(f)
            ax.plot(acc.index, acc.values, lw=2.2, label=label); n += 1
            print(f"   {label:16s} <- {f}")
        if n == 0:
            plt.close(fig); print("   (skipped: no data)"); continue
        if not a.no_target_line:
            ax.axhline(target, color="0.3", ls=":", lw=1.2)
        ax.set_title("Test Accuracy"); ax.set_xlabel("Rounds"); ax.set_ylabel("Accuracy (%)")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(MultipleLocator(xs)); ax.yaxis.set_major_locator(MultipleLocator(ys))
        ax.grid(True, alpha=0.3)
        leg = ax.legend(loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.3))
        leg.get_frame().set_edgecolor("#cccccc")
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        out = os.path.join(fc.FIG_DIR, f"{name}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"   [ok] {out}")


if __name__ == "__main__":
    main()
