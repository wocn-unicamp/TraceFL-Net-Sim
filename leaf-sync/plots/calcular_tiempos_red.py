#!/usr/bin/env python3
"""
Mean round duration and training time to the target accuracy measured in the
NETWORK SIMULATION (Section 5.2, Figure 14), for the configurations of Tables 5 and 6.

Source: the simulator outputs traces/net/metrics_network_heterogeneous_<app>_<config>_
bg_multi_tx_1.0_fp_500000000_seed_<seed>.csv (5 seeds), the same files that
traces/plot_fl_training_time.py uses for Figure 14.

Same definition as round_breakdown() in traces/plot_fl_training_time.py:
  arrival(i, r) = computation-time + client-queue-delay + propagation-delay + station-queue-delay
  round(r)      = max_i arrival(i, r)            (the round ends when the last update arrives)
  computing(r)  = max_i computation-time(i, r)   (same round with an ideal network)
  mean round    = mean of round(r) over rounds 1-250 (CNN; as Figure 14(a)) or 1-50 (LSTM)
                  and then mean over the seeds
  total time    = #rounds to the target (Tables 5-6) x mean round

Check: 500 x mean round (CNN) and 50 x mean round (LSTM) must give the bars of Figure 14.

Usage (from anywhere):
  python3 calcular_tiempos_red.py                      # repo in ~/github/TraceFL-Net-Sim
  python3 calcular_tiempos_red.py --repo /path/to/TraceFL-Net-Sim
"""
import argparse
import glob
import os
import re

import pandas as pd

ARRIVAL = ["computation-time", "client-queue-delay", "propagation-delay", "station-queue-delay"]

CNN = [("fedavg", 20, 1.0), ("fedavg", 30, 1.0), ("fedavg", 50, 1.0),
       ("minibatch", 20, 0.9), ("minibatch", 20, 0.8), ("minibatch", 20, 0.6),
       ("minibatch", 20, 0.5), ("minibatch", 20, 0.4), ("minibatch", 20, 0.2),
       ("fedavg", 3, 1.0), ("fedavg", 5, 1.0), ("fedavg", 10, 1.0)]
LSTM = [("fedavg", 5, 1.0), ("fedavg", 10, 1.0), ("fedavg", 20, 1.0),
        ("minibatch", 10, 0.2), ("minibatch", 10, 0.5), ("minibatch", 10, 0.8),
        ("fedavg", 3, 1.0), ("fedavg", 4, 1.0), ("fedavg", 8, 1.0),
        ("minibatch", 10, 0.4), ("minibatch", 10, 0.6), ("minibatch", 10, 0.9)]


def files_for(net_dir, app, kind, clients, beta):
    if kind == "fedavg":
        stem = f"{app}_fedavg_c_{clients}_e_1"
    else:
        mb = "1" if beta == 1.0 else f"{beta:g}"
        stem = f"{app}_minibatch_c_{clients}_mb_{mb}"
    pat = os.path.join(net_dir, f"metrics_network_heterogeneous_{stem}_bg_multi_tx_1*_fp_500000000_seed_*.csv")
    by_seed = {}
    for f in sorted(glob.glob(pat)):
        if re.search(r"_tx_1(\.0)?_fp_", f):                       # no frame loss
            by_seed.setdefault(re.search(r"seed_(\d+)", f).group(1), f)
    return by_seed


def mean_round(path, max_round):
    d = pd.read_csv(path)
    d["arrival"] = d[ARRIVAL].sum(axis=1)
    g = d[d.round_number <= max_round].groupby("round_number")
    return g["arrival"].max().mean(), g["computation-time"].max().mean(), int(d.round_number.max())


def fmt(sec):
    s = int(round(sec))
    return f"{s // 60}m {s % 60:02d}s"


def read_targets(tables_dir, app):
    names = {"femnist": ["cnn_rounds_time_load.csv", "table5_cnn.csv"],
             "shakespeare": ["lstm_rounds_time_load.csv", "table6_lstm.csv"]}[app]
    for n in names:
        p = os.path.join(tables_dir, n)
        if os.path.isfile(p):
            t = pd.read_csv(p)
            return {(int(r.clients), round(float(r.beta), 1)): r for _, r in t.iterrows()}, p
    return {}, None


def run(repo, tables_dir, app, configs, max_round, fig_rounds, show_files=False):
    net_dir = os.path.join(repo, "traces", "net")
    targets, tpath = read_targets(tables_dir, app)
    label = "CNN (FEMNIST)" if app == "femnist" else "LSTM (Shakespeare)"
    print(f"\n=== {label}: rondas 1-{max_round} de cada archivo, media de las semillas")
    print(f"    rondas hasta el objetivo y valores Monte Carlo de: {tpath or '(no encontrado)'}")
    print(f"{'config':>17s} | {'por semilla: ronda media (s)':<44s} | {'ronda red':>9s} {'cómputo':>8s} | "
          f"{'rondas':>6s} {'total red':>9s} | {'MC ronda':>8s} {'MC total':>8s} | {fig_rounds} rondas (Fig.14)")
    for kind, c, b in configs:
        seeds = files_for(net_dir, app, kind, c, b)
        if not seeds:
            print(f"{c:3d} cl, beta {b:.1f} | sin archivos en {net_dir}")
            continue
        vals = {s: mean_round(f, max_round) for s, f in seeds.items()}
        tot = sum(v[0] for v in vals.values()) / len(vals)
        comp = sum(v[1] for v in vals.values()) / len(vals)
        per_seed = " ".join(f"{s}:{v[0]:.2f}" for s, v in vals.items())
        n_rounds = sorted({v[2] for v in vals.values()})
        r = targets.get((c, round(b, 1)))
        if r is not None and not pd.isna(r.rounds):
            rounds = int(r.rounds)
            net_total, mc_r, mc_t = fmt(rounds * tot), f"{r.round_duration_s:.2f}", str(r.total_time)
        else:
            rounds, net_total = "-", "-"
            mc_r = f"{r.round_duration_s:.2f}" if r is not None else "-"
            mc_t = "-"
        print(f"{c:3d} cl, beta {b:.1f} | {per_seed:<44s} | {tot:8.2f}s {comp:7.2f}s | "
              f"{str(rounds):>6s} {net_total:>9s} | {mc_r:>8s} {mc_t:>8s} | {fig_rounds * tot / 60:6.1f} min"
              f"   [rondas en el archivo: {'/'.join(map(str, n_rounds))}]")
        if show_files:
            print(f"{'':17s}   archivo: {os.path.basename(next(iter(seeds.values())))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.path.expanduser("~/github/TraceFL-Net-Sim"))
    ap.add_argument("--tables", default=None, help="carpeta con las tablas 5-6 en CSV "
                    "(por defecto <repo>/leaf-sync/plots/tables)")
    ap.add_argument("--lstm-mb-clients", type=int, default=10,
                    help="clientes de las simulaciones de mini-batch del LSTM (10 o 20)")
    ap.add_argument("--files", action="store_true", help="muestra el archivo usado en cada fila")
    a = ap.parse_args()
    tables = a.tables or os.path.join(a.repo, "leaf-sync", "plots", "tables")
    lstm = [(k, a.lstm_mb_clients if k == "minibatch" else c, b) for k, c, b in LSTM]
    run(a.repo, tables, "femnist", CNN, max_round=250, fig_rounds=500, show_files=a.files)
    run(a.repo, tables, "shakespeare", lstm, max_round=50, fig_rounds=50, show_files=a.files)
    print("\nLa última columna debe coincidir con la altura de las barras de la Figura 14.")


if __name__ == "__main__":
    main()
