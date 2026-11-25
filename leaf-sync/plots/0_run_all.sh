#!/usr/bin/env bash
# =============================================================================
# 0_run_all.sh - runs the whole analysis of leaf-sync/plots in order (1 -> 8).
#
#   ./0_run_all.sh                  Monte Carlo with 10^6 replications (as in the paper)
#   MC_N=200000 ./0_run_all.sh      quicker check
#   SKIP_FITS=1 ./0_run_all.sh      skip the fits (steps 1-2, ~20 min); reuse params/
#
# Log: logs/run_all_<date>.log
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
MC_N="${MC_N:-1000000}"
mkdir -p logs
LOG="logs/run_all_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "== $*"; }

if [[ "${SKIP_FITS:-0}" != "1" ]]; then
  step "1/8 LSTM demand: shifted log-normal fit";        python3 1_fit_lstm_lognormal.py
  step "2/8 CNN demand: log-normal mixture fit (~20 min)"; python3 2_fit_cnn_lognormal_mixture.py
else
  echo "SKIP_FITS=1: steps 1-2 skipped, using the models already in params/"
fi
step "3/8 Empirical vs. model CDF of the demand";          python3 3_plot_demand_cdfs.py
step "4/8 CNN mixture components";                         python3 4_plot_cnn_mixture_components.py
step "5/8 Accuracy vs. rounds";                            python3 5_plot_accuracy_vs_rounds.py
step "6/8 Monte Carlo per capacity profile (n=${MC_N})";   python3 6_monte_carlo_capacity_profiles.py --n "${MC_N}"
step "7/8 Rounds, time and load to the target accuracy (n=${MC_N})"
python3 7_rounds_time_load_to_target.py --n "${MC_N}"
echo "   truncation sensitivity (clip / no truncation)"
python3 7_rounds_time_load_to_target.py --n "${MC_N}" --trunc-rule none --suffix _no_truncation >/dev/null
python3 7_rounds_time_load_to_target.py --n "${MC_N}" --trunc-rule clip --suffix _clip >/dev/null
step "8/8 Consistency check";                              python3 8_check_consistency.py

echo
echo "Done: params/, tables/, figures/paper/   (log: ${LOG})"
