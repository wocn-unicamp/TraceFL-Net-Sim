#!/usr/bin/env python3
"""
Tables 5 and 6 - rounds to reach the target accuracy, round duration, total
training time and average offered load.   (No script for these tables existed.)

Definitions (one per column, all reproducible):
  #Rounds         first evaluated round whose unweighted mean test accuracy >= target
                  (LEAF evaluates every 20 rounds for the CNN, every 2 rounds for the LSTM)
  Round duration  mean round duration E[max_i T_i], T_i = X_i / (C_i S_d): mean time of the
                  slowest client in a synchronous round (Monte Carlo, --n replications);
                  X_i from the fitted demand model of that beta (truncated, rejection),
                  C_i base capacity from the profile (default bimodal, same as the network
                  simulation), S_d Amdahl speed-up (4 cores: CNN 3.478, LSTM 1.429;
                  --no-amdahl for single-core devices)
  Total time      #Rounds x Round duration
  Average load    C x S x 8 / Round duration,  S = model-update size from the LEAF traces
                  (CNN 26.414840 MB, LSTM 3.271488 MB)

COMPUTATION ONLY: communication delay over the shared link is NOT included, so the
total times are lower bounds of the time over the shared network (with Amdahl the
computation matches the computation component of the network simulation).

Writes tables/cnn_rounds_time_load.csv, tables/lstm_rounds_time_load.csv and tables/rounds_time_load.md
"""
import argparse
import os

import numpy as np
import pandas as pd

import fl_common as fc


def to_md(df):
    try:
        return df.to_markdown(index=False)          # needs 'tabulate'
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def fmt_time(s):
    m, r = divmod(int(round(s)), 60)
    return f"{m}m {r}s"


def expected_round(dataset, beta, clients, n, profile, seed, rule="reject", amdahl=True):
    p = fc.read_params(dataset, beta)
    rng = np.random.default_rng(seed)
    X = fc.sample_demand(p, (n, clients), rng, rule=rule)
    C = fc.sample_effective_capacities(profile, (n, clients), rng, dataset, amdahl) * 1e9
    Tmax = (X / C).max(axis=1)
    return float(Tmax.mean()), float(np.quantile(Tmax, 0.95))


def build(dataset, target, configs, a, max_round=None):
    rows = []
    S_mbit = fc.MODEL_BYTES[dataset] * 8 / 1e6
    for clients, beta in configs:
        f = fc.stat_path(dataset, beta, clients, a.stat_dir or fc.STAT_DIRS)
        if f is None:
            print(f"[missing stat] {dataset} C={clients} beta={beta}")
            rounds, last = None, None
        else:
            acc = fc.accuracy_curve(f)
            if max_round:
                acc = acc[acc.index <= max_round]          # same horizon as the figure
            rounds = fc.rounds_to_target(acc, target)
            last = (int(acc.index.max()), float(acc.iloc[-1]))
        Er, p95 = expected_round(dataset, beta, clients, a.n, a.profile, a.seed, a.trunc_rule, not a.no_amdahl)
        r = dict(target_pct=target, clients=clients, beta=beta, rounds=rounds,
                 round_duration_s=round(Er, 2), round_p95_s=round(p95, 2),
                 total_time=fmt_time(rounds * Er) if rounds else (f"not reached in {max_round}" if max_round else "not reached"),
                 total_time_s=round(rounds * Er, 1) if rounds else None,
                 avg_load_mbps=round(clients * S_mbit / Er, 2),
                 stat_file=os.path.relpath(f, fc.HERE) if f else None,
                 last_eval=f"round {last[0]}: {last[1]:.1f}%" if last else None)
        rows.append(r)
        print(f"  C={clients:2d} beta={beta:3.1f}  rounds={str(rounds):>5s}  E[round]={Er:6.2f}s  "
              f"total={r['total_time']:>10s}  load={r['avg_load_mbps']:8.2f} Mbps   <- {r['stat_file']}")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--profile", default="bimodal", choices=list(fc.CAPACITY_PROFILES))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cnn-minibatch-clients", type=int, default=20,
                    help="clients of the CNN mini-batch rows of Table 5 (20 = same experiments as Fig. 9b)")
    ap.add_argument("--cnn-minibatch-betas", type=float, nargs="*", default=[0.9, 0.8, 0.6, 0.5, 0.4, 0.2],
                    help="mini-batch fractions of Table 5 (default: all curves of Fig. 9b)")
    ap.add_argument("--cnn-max-round", type=int, default=500,
                    help="rounds-to-target searched only up to this round (x-axis limit of Fig. 9)")
    ap.add_argument("--stat-dir", action="append")
    ap.add_argument("--trunc-rule", choices=["reject", "clip", "none"], default="reject",
                    help="sensitivity analysis of the upper-truncation rule (reviewer point 3)")
    ap.add_argument("--suffix", default="", help="appended to output file names")
    ap.add_argument("--no-amdahl", action="store_true", help="single-core capacities (no speed-up)")
    a = ap.parse_args()

    cm = a.cnn_minibatch_clients
    print("Table 5 (CNN, target 65%)")
    cfg5 = [(20, 1.0), (30, 1.0), (50, 1.0)] + [(cm, b) for b in a.cnn_minibatch_betas]
    t5 = build("femnist", 65, cfg5, a, max_round=a.cnn_max_round)
    print("Table 6 (LSTM, target 40%)")
    t6 = build("shakespeare", 40, [(5, 1.0), (10, 1.0), (20, 1.0), (10, 0.2), (10, 0.5), (10, 0.8)], a)

    fc.ensure_dir(fc.TAB_DIR)
    t5.to_csv(os.path.join(fc.TAB_DIR, f"cnn_rounds_time_load{a.suffix}.csv"), index=False)
    t6.to_csv(os.path.join(fc.TAB_DIR, f"lstm_rounds_time_load{a.suffix}.csv"), index=False)
    cols = ["target_pct", "clients", "beta", "rounds", "round_duration_s", "total_time", "avg_load_mbps"]
    note = ("\n*Computation-only estimates: round duration = expected completion time of the slowest client "
            f"(Monte Carlo, n={a.n}, {a.profile} capacity profile, "
            f"{'no Amdahl speed-up' if a.no_amdahl else 'Amdahl speed-up with 4 cores'}, "
            f"truncation rule: {a.trunc_rule}); communication delay over the shared "
            "link is not included.*\n")
    with open(os.path.join(fc.TAB_DIR, f"rounds_time_load{a.suffix}.md"), "w") as f:
        f.write("## Table 5 - CNN (65%)\n\n" + to_md(t5[cols + ["last_eval", "stat_file"]]) + "\n" + note)
        f.write("\n## Table 6 - LSTM (40%)\n\n" + to_md(t6[cols]) + "\n" + note)
    print(f"[ok] tables/cnn_rounds_time_load{a.suffix}.csv, tables/lstm_rounds_time_load{a.suffix}.csv, tables/rounds_time_load{a.suffix}.md")


if __name__ == "__main__":
    main()
