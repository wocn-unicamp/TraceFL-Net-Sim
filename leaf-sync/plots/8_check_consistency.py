#!/usr/bin/env python3
"""
Final consistency check of the outputs (run after scripts 1-7).

  * every fitted demand model exists (params/lstm_beta_*.json, params/cnn_beta_*.json)
  * the Monte Carlo of the capacity profiles (script 6) used the Amdahl speed-up
  * the bimodal profile of script 6 (20 clients, beta = 1.0) and the row
    (20 clients, beta = 1.0) of the CNN table of script 7 report the same mean round
    duration and average offered load (reviewer point 2: figure and table must give
    the same statistic)
  * prints the values quoted in the text of the paper

Exit code 1 if a check fails.
"""
import os
import sys

import pandas as pd

import fl_common as fc

PAPER_PROFILES = ["dirac", "bimodal", "gaussian", "lognormal"]
failed = False


def check(cond, ok_msg, fail_msg):
    global failed
    print(("OK     " if cond else "ERROR  ") + (ok_msg if cond else fail_msg))
    failed |= not cond


def main():
    # 1. fitted models -------------------------------------------------------------------
    missing = [f"{ds} beta={b}" for ds in ("shakespeare", "femnist") for b in fc.BETAS
               if not os.path.isfile(fc.params_path(ds, b))]
    check(not missing, "fitted models in params/ for every beta",
          f"missing models: {missing} (run 1_fit_lstm_lognormal.py and 2_fit_cnn_lognormal_mixture.py)")

    # 2. Monte Carlo of the capacity profiles --------------------------------------------
    mc_path = os.path.join(fc.TAB_DIR, "monte_carlo_summary.csv")
    cnn_path = os.path.join(fc.TAB_DIR, "cnn_rounds_time_load.csv")
    lstm_path = os.path.join(fc.TAB_DIR, "lstm_rounds_time_load.csv")
    for p, script in [(mc_path, "6_monte_carlo_capacity_profiles.py"),
                      (cnn_path, "7_rounds_time_load_to_target.py"),
                      (lstm_path, "7_rounds_time_load_to_target.py")]:
        check(os.path.isfile(p), f"{os.path.relpath(p, fc.HERE)} exists",
              f"{os.path.relpath(p, fc.HERE)} not found (run {script})")
    if failed:
        sys.exit(1)

    mc = pd.read_csv(mc_path).set_index("profile")
    amdahl = mc["amdahl"].astype(str).str.lower().eq("true").all()
    check(amdahl, "Monte Carlo with the Amdahl speed-up",
          "monte_carlo_summary.csv was produced with --no-amdahl (run script 6 without it)")

    # 3. figure (bimodal profile) vs. table (20 clients, beta = 1.0) ---------------------
    cnn = pd.read_csv(cnn_path)
    row = cnn[(cnn.clients == 20) & (cnn.beta == 1.0)]
    if "bimodal" in mc.index and len(row):
        b, r = mc.loc["bimodal"], row.iloc[0]
        same = (abs(b.E_round_s - r.round_duration_s) <= 0.03
                and abs(b.avg_load_mbps / r.avg_load_mbps - 1) <= 0.01)
        check(same,
              f"bimodal profile = CNN table (20 clients, beta 1.0): mean round duration "
              f"{b.E_round_s:.2f} s vs {r.round_duration_s:.2f} s, offered load "
              f"{b.avg_load_mbps:.1f} vs {r.avg_load_mbps:.1f} Mbps",
              f"bimodal profile ({b.E_round_s:.2f} s, {b.avg_load_mbps:.1f} Mbps) differs from the "
              f"CNN table ({r.round_duration_s:.2f} s, {r.avg_load_mbps:.1f} Mbps): run 6 and 7 "
              f"with the same fit, both with Amdahl")
    else:
        check(False, "", "bimodal profile or row (20 clients, beta 1.0) not found")

    # 4. values quoted in the text --------------------------------------------------------
    print("\nMonte Carlo, 20 clients, beta = 1.0 (values quoted in the text):")
    print(f"  {'profile':10s} {'mean round':>10s} {'p99.9 client':>12s} {'p90 client':>10s} "
          f"{'peak':>9s} {'average':>9s}")
    for prof in [p for p in PAPER_PROFILES if p in mc.index]:
        r = mc.loc[prof]
        print(f"  {prof:10s} {r.E_round_s:9.2f}s {r.p999_client_time_s:11.2f}s "
              f"{r.p90_client_time_s:9.2f}s {r.peak_load_mbps / 1e3:6.2f}Gbps "
              f"{r.avg_load_mbps / 1e3:6.2f}Gbps")

    for name, path in [("CNN", cnn_path), ("LSTM", lstm_path)]:
        t = pd.read_csv(path)
        print(f"\nRounds / time / load to the target accuracy - {name}:")
        for _, r in t.iterrows():
            rounds = "-" if pd.isna(r.rounds) else f"{int(r.rounds)}"
            print(f"  {int(r.clients):3d} clients  beta {r.beta:.1f}  rounds {rounds:>4s}  "
                  f"mean round {r.round_duration_s:6.2f} s  total {str(r.total_time):>8s}  "
                  f"load {r.avg_load_mbps:9.2f} Mbps")

    print(f"\nModel-update size: CNN {fc.MODEL_BYTES['femnist'] / 1e6:.2f} MB, "
          f"LSTM {fc.MODEL_BYTES['shakespeare'] / 1e6:.2f} MB")
    print("\nAll checks passed." if not failed else "\nSome checks FAILED (see ERROR above).")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
