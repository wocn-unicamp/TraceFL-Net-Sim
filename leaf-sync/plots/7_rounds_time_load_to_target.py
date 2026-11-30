#!/usr/bin/env python3
"""
Tables 5 and 6 - rounds to reach the target accuracy, round duration, total
training time and average offered load, for EVERY configuration of Figs. 9 and 10.

Rows (the same experiments as the accuracy curves drawn by 5_plot_accuracy_vs_rounds.py):
  Table 5 (CNN)   clients 3, 5, 10, 20, 30, 50 with beta = 1.0      (Fig. 9a)
                  beta 0.9, 0.8, 0.6, 0.5, 0.4, 0.2 with 20 clients  (Fig. 9b)
  Table 6 (LSTM)  clients 3, 4, 5, 8, 10, 20 with beta = 1.0       (Fig. 10a)
                  beta 0.9, 0.8, 0.6, 0.5, 0.4, 0.2 with 10 clients  (Fig. 10b)
Target accuracies: fl_common.TARGETS (65 % CNN, 45 % LSTM), the same values drawn as the
dotted line of Figs. 9-10; --cnn-target / --lstm-target override them (then rerun script 5
with the same options so that the figures show the same target).
A configuration whose accuracy curve does not reach the target within the horizon of the
figure (500 rounds for the CNN, 50 rounds for the LSTM) stays in the table: #Rounds and the
total time are '--' and the accuracy at the last evaluated round is given in the footnote.
Its mean round duration and average offered load are still reported, because they do not
depend on the accuracy.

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

Writes tables/cnn_rounds_time_load.csv, tables/lstm_rounds_time_load.csv,
tables/rounds_time_load.md and tables/rounds_time_load_tables.tex (Tables 5 and 6 of the
paper in LaTeX, complete: caption, header, rows and footnote, generated from the same numbers)
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

import fl_common as fc

# figure of the paper that shows each capacity profile (caption of Table 5)
PROFILE_FIGURE = {"dirac": "fig:dirac-triad", "bimodal": "fig:bimodal-triad",
                  "gaussian": "fig:gauss-triad", "lognormal": "fig:logn-triad"}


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
    """configs: list of (clients, beta, experiment) with experiment 'clients' or 'minibatch'."""
    rows = []
    S_mbit = fc.MODEL_BYTES[dataset] * 8 / 1e6
    for clients, beta, experiment in configs:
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
        r = dict(target_pct=target, experiment=experiment, clients=clients, beta=beta, rounds=rounds,
                 round_duration_s=round(Er, 2), round_p95_s=round(p95, 2),
                 total_time=fmt_time(rounds * Er) if rounds else (f"not reached in {max_round}" if max_round else "not reached"),
                 total_time_s=round(rounds * Er, 1) if rounds else None,
                 avg_load_mbps=round(clients * S_mbit / Er, 2),
                 last_round=last[0] if last else None,
                 last_acc_pct=round(last[1], 1) if last else None,
                 round_duration_exact_s=Er,
                 stat_file=os.path.relpath(f, fc.HERE) if f else None,
                 last_eval=f"round {last[0]}: {last[1]:.1f}%" if last else None)
        rows.append(r)
        print(f"  C={clients:2d} beta={beta:3.1f}  rounds={str(rounds):>5s}  E[round]={Er:6.2f}s  "
              f"total={r['total_time']:>18s}  load={r['avg_load_mbps']:8.2f} Mbps  "
              f"acc@{r['last_round']}={r['last_acc_pct']}%   <- {r['stat_file']}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- LaTeX
HEADER = r"""\begin{tabular}{ccc|cccc}
\hline
\multicolumn{1}{c}{Target} & \multicolumn{2}{c|}{Configuration} & \multicolumn{4}{c}{Results} \\
Accuracy & \#Clients & Batch Size & \#Rounds & Mean Round & Total Training & Average Offered \\
         &           & ($\beta$)  &          & Duration   & Time           & Load (Mbps)      \\
\hline"""


def join_list(items):
    """'a', 'a and b', 'a, b and c' (same style as the footnote of the paper)."""
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" and {items[-1]}"


def latex_rows(df, horizon):
    """Body of the tabular (\\hline between the two experiments) and footnote.
    Same rounding as the CSV: mean round duration with 2 decimals, load with 2 decimals."""
    out, prev = [], None
    for _, r in df.iterrows():
        if prev is not None and r.experiment != prev:
            out.append("\\hline")
        prev = r.experiment
        reached = not pd.isna(r.rounds)
        rounds = f"{int(r.rounds)}" if reached else "--$^{\\dagger}$"
        total = r.total_time if reached else "--"
        dur = f"{r.round_duration_s:.2f}\\,s"
        out.append(f"{r.target_pct:g}\\% & {int(r.clients)} & {r.beta:.1f} & {rounds} & {dur} & "
                   f"{total} & {r.avg_load_mbps:.2f} \\\\")
    out.append("\\hline")
    foot = latex_footnote(df, horizon)
    if foot:
        out.append(" \\\\\n".join(f"\\multicolumn{{7}}{{l}}{{\\footnotesize {ln}}}" for ln in foot))
    return out


def latex_footnote(df, horizon):
    """Footnote of the configurations that do not reach the target, one line per experiment
    (clients, mini-batch) so that it never widens the table."""
    miss = df[df.rounds.isna()]
    if miss.empty:
        return []
    parts = []
    for exp in ("clients", "minibatch"):
        m = miss[miss.experiment == exp]
        if m.empty:
            continue
        accs = join_list([f"{v:.1f}\\%" for v in m.last_acc_pct])
        if exp == "clients":
            parts.append(f"{accs} for {join_list([int(c) for c in m.clients])} clients")
        else:
            b = [f"{v:g}" for v in m.beta]
            parts.append(f"{accs} for " + join_list([f"$\\beta={b[0]}$"] + b[1:]))
    rounds = set(int(v) for v in miss.last_round.dropna())
    at = f"at round {horizon}" if rounds == {horizon} else "at the last evaluated round"
    head = f"$^{{\\dagger}}$Target not reached within {horizon} rounds (accuracy {at}: "
    return [(head if i == 0 else "\\phantom{$^{\\dagger}$}") + t + (")." if i == len(parts) - 1 else ";")
            for i, t in enumerate(parts)]


def n_latex(n):
    e = math.log10(n)
    return f"$10^{{{int(round(e))}}}$" if abs(e - round(e)) < 1e-12 else f"${n:,}$".replace(",", "{,}")


def captions(a):
    if a.no_amdahl:
        s5 = s6 = "without Amdahl speedup"
    else:
        s5 = f"Amdahl speedup $S={fc.amdahl_speedup('femnist'):.3f}$"
        s6 = f"Amdahl speedup $S={fc.amdahl_speedup('shakespeare'):.3f}$"
    prof = (f"{a.profile} capacity profile of Figure~\\ref{{{PROFILE_FIGURE[a.profile]}}}"
            if a.profile in PROFILE_FIGURE else f"{a.profile} capacity profile")
    c5 = (f"\\caption{{Configurations required to reach the {a.cnn_target:g}\\% target accuracy for the CNN-Based Image\n"
          f"Classification application. \\#Rounds is the first evaluated round whose mean test accuracy\n"
          f"reaches the target in Figure~\\ref{{fig:acc_femnist}} (Figure~\\ref{{fig:femnist_clients}} for the rows with "
          f"$\\beta=1.0$; {a.cnn_minibatch_clients} clients for the mini-batch rows, Figure~\\ref{{fig:femnist_minibatch}}; accuracy is\n"
          f"evaluated every 20 rounds and searched up to round {a.cnn_max_round}). Mean round duration is the average,\n"
          f"over {n_latex(a.n)} Monte Carlo replications, of the local computation time of the slowest client\n"
          f"({prof}, {s5}). Communication delay over the\n"
          f"shared link is not included; total training times are therefore computation-only lower\n"
          f"bounds.}}\n\\label{{tab:cnn_target}}")
    c6 = (f"\\caption{{Configurations required to reach the {a.lstm_target:g}\\% target accuracy for the LSTM-based Next\n"
          f"Character Prediction application. Definitions as in Table~\\ref{{tab:cnn_target}} ({s6}), "
          f"with the accuracy curves of Figure~\\ref{{fig:acc_shakes}} ({a.lstm_minibatch_clients} clients for the mini-batch rows); "
          f"accuracy is evaluated every two rounds and searched up to round {a.lstm_max_round}. Computation-only estimates: "
          f"communication delay\nis not included.}}\n\\label{{tab:lstm_target}}")
    return c5, c6


def latex_table(caption, rows):
    return "\n".join(["\\begin{table*}[t]", "\\centering", caption, HEADER] + rows
                     + ["\\end{tabular}", "\\end{table*}"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--profile", default="bimodal", choices=list(fc.CAPACITY_PROFILES))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cnn-target", type=float, default=fc.TARGETS["femnist"],
                    help="target accuracy (%%) of Table 5 (default: fl_common.TARGETS, dotted line of Fig. 9)")
    ap.add_argument("--cnn-clients", type=int, nargs="*", default=[3, 5, 10, 20, 30, 50],
                    help="clients of the FedAvg rows of Table 5, beta = 1.0 (default: all curves of Fig. 9a)")
    ap.add_argument("--cnn-minibatch-clients", type=int, default=20,
                    help="clients of the CNN mini-batch rows of Table 5 (20 = same experiments as Fig. 9b)")
    ap.add_argument("--cnn-minibatch-betas", type=float, nargs="*", default=[0.9, 0.8, 0.6, 0.5, 0.4, 0.2],
                    help="mini-batch fractions of Table 5 (default: all curves of Fig. 9b)")
    ap.add_argument("--cnn-max-round", type=int, default=500,
                    help="rounds-to-target searched only up to this round (x-axis limit of Fig. 9)")
    ap.add_argument("--lstm-target", type=float, default=fc.TARGETS["shakespeare"],
                    help="target accuracy (%%) of Table 6 (default: fl_common.TARGETS, dotted line of Fig. 10)")
    ap.add_argument("--lstm-clients", type=int, nargs="*", default=[3, 4, 5, 8, 10, 20],
                    help="clients of the FedAvg rows of Table 6, beta = 1.0 (default: all curves of Fig. 10a)")
    ap.add_argument("--lstm-minibatch-clients", type=int, default=10,
                    help="clients of the LSTM mini-batch rows of Table 6 (10 = same experiments as Fig. 10b)")
    ap.add_argument("--lstm-minibatch-betas", type=float, nargs="*", default=[0.9, 0.8, 0.6, 0.5, 0.4, 0.2],
                    help="mini-batch fractions of Table 6 (default: all curves of Fig. 10b)")
    ap.add_argument("--lstm-max-round", type=int, default=50,
                    help="rounds-to-target searched only up to this round (x-axis limit of Fig. 10)")
    ap.add_argument("--stat-dir", action="append")
    ap.add_argument("--trunc-rule", choices=["reject", "clip", "none"], default="reject",
                    help="sensitivity analysis of the upper-truncation rule (reviewer point 3)")
    ap.add_argument("--suffix", default="", help="appended to output file names")
    ap.add_argument("--no-amdahl", action="store_true", help="single-core capacities (no speed-up)")
    a = ap.parse_args()

    print(f"Table 5 (CNN, target {a.cnn_target:g}%)")
    cfg5 = ([(c, 1.0, "clients") for c in a.cnn_clients]
            + [(a.cnn_minibatch_clients, b, "minibatch") for b in a.cnn_minibatch_betas])
    t5 = build("femnist", a.cnn_target, cfg5, a, max_round=a.cnn_max_round)
    print(f"Table 6 (LSTM, target {a.lstm_target:g}%)")
    cfg6 = ([(c, 1.0, "clients") for c in a.lstm_clients]
            + [(a.lstm_minibatch_clients, b, "minibatch") for b in a.lstm_minibatch_betas])
    t6 = build("shakespeare", a.lstm_target, cfg6, a, max_round=a.lstm_max_round)

    fc.ensure_dir(fc.TAB_DIR)
    t5.to_csv(os.path.join(fc.TAB_DIR, f"cnn_rounds_time_load{a.suffix}.csv"), index=False)
    t6.to_csv(os.path.join(fc.TAB_DIR, f"lstm_rounds_time_load{a.suffix}.csv"), index=False)
    cols = ["target_pct", "clients", "beta", "rounds", "round_duration_s", "total_time", "avg_load_mbps", "last_eval"]
    note = ("\n*Computation-only estimates: round duration = expected completion time of the slowest client "
            f"(Monte Carlo, n={a.n}, {a.profile} capacity profile, "
            f"{'no Amdahl speed-up' if a.no_amdahl else 'Amdahl speed-up with 4 cores'}, "
            f"truncation rule: {a.trunc_rule}); communication delay over the shared "
            "link is not included.*\n")
    with open(os.path.join(fc.TAB_DIR, f"rounds_time_load{a.suffix}.md"), "w") as f:
        f.write(f"## Table 5 - CNN ({a.cnn_target:g}%)\n\n" + to_md(t5[cols + ["stat_file"]]) + "\n" + note)
        f.write(f"\n## Table 6 - LSTM ({a.lstm_target:g}%)\n\n" + to_md(t6[cols + ["stat_file"]]) + "\n" + note)

    c5, c6 = captions(a)
    tex = os.path.join(fc.TAB_DIR, f"rounds_time_load_tables{a.suffix}.tex")
    with open(tex, "w") as f:
        if a.trunc_rule != "reject" or a.no_amdahl or a.profile != "bimodal" or a.n != 1_000_000:
            f.write("% ********************************************************************************\n"
                    "% SENSITIVITY / TEST RUN - these are NOT the tables of the paper\n"
                    f"% (truncation={a.trunc_rule}, profile={a.profile}, n={a.n}"
                    f"{', no Amdahl' if a.no_amdahl else ''})\n"
                    "% ********************************************************************************\n")
        f.write(f"% Tables 5 and 6, generated by 7_rounds_time_load_to_target.py (n={a.n}, profile={a.profile}, "
                f"{'no Amdahl' if a.no_amdahl else 'Amdahl'}, truncation={a.trunc_rule}, seed={a.seed}, "
                f"targets {a.cnn_target:g}% / {a.lstm_target:g}%).\n")
        f.write("% Replace the two table* environments of Section 5.3.2 with these.\n\n")
        f.write(f"% ---- Table 5 (CNN, target {a.cnn_target:g}%) ----\n")
        f.write(latex_table(c5, latex_rows(t5, a.cnn_max_round)) + "\n\n")
        f.write(f"% ---- Table 6 (LSTM, target {a.lstm_target:g}%) ----\n")
        f.write(latex_table(c6, latex_rows(t6, a.lstm_max_round)) + "\n")
    print(f"[ok] tables/cnn_rounds_time_load{a.suffix}.csv, tables/lstm_rounds_time_load{a.suffix}.csv, "
          f"tables/rounds_time_load{a.suffix}.md, tables/rounds_time_load_tables{a.suffix}.tex")


if __name__ == "__main__":
    main()
