#!/usr/bin/env python3
"""
Table 2 - shifted log-normal fit of the per-round FLOP demand (LSTM, Shakespeare).

Method: full 3-parameter maximum likelihood, scipy.stats.lognorm.fit
(shape = sigma_log, loc = shift, scale = exp(mu_log)), on the 20-client traces
(fedavg_c_20 for beta = 1.0, minibatch_c_20_mb_<beta> otherwise).
This reproduces the published Table 2 to the last decimal.

Upper truncation point U = maximum FLOP value observed in the fitted trace.
KS is reported against the untruncated law (as published) and the truncated law.

Writes: params/lstm_beta_<beta>.json, tables/lstm_lognormal_fit.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

import fl_common as fc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sys-dir", default=fc.SYS_DIR)
    a = ap.parse_args()

    rows = []
    for b in fc.BETAS:
        path = fc.sys_trace_path("shakespeare", b, sys_dir=a.sys_dir)
        x = fc.load_flops(path)
        sigma, loc, scale = stats.lognorm.fit(x)
        p = dict(dataset="shakespeare", model="shifted_lognormal", beta=b,
                 source=os.path.basename(path), n=int(x.size),
                 w=[1.0], mu_log=[float(np.log(scale))], sigma_log=[float(sigma)], loc=float(loc),
                 upper_trunc=float(x.max()), upper_rule="observed maximum of the fitted trace",
                 fit_method="scipy.stats.lognorm.fit (3-parameter MLE)")
        p["ks"] = fc.ks_statistic(x, p=p, truncated=False)
        p["ks_truncated"] = fc.ks_statistic(x, p=p, truncated=True)
        FU = fc.model_cdf([p["upper_trunc"]], p, truncated=False)[0]
        p["tail_mass_above_U"] = float(1.0 - FU)
        p["emp_mean"] = float(x.mean())
        fc.write_params(fc.params_path("shakespeare", b), p)
        rows.append(dict(beta=b, mu_log=p["mu_log"][0], sigma_log=p["sigma_log"][0], loc=p["loc"],
                         KS=p["ks"], KS_truncated=p["ks_truncated"], upper_trunc_GFLOP=p["upper_trunc"] / 1e9,
                         P_X_above_U=p["tail_mass_above_U"], n=p["n"], source=p["source"]))

    df = pd.DataFrame(rows)
    fc.ensure_dir(fc.TAB_DIR)
    out = os.path.join(fc.TAB_DIR, "lstm_lognormal_fit.csv")
    df.to_csv(out, index=False)
    with pd.option_context("display.float_format", "{:.9g}".format, "display.width", 200):
        print(df.drop(columns="source").to_string(index=False))
    print(f"\n[ok] {out}  and params/lstm_beta_*.json")


if __name__ == "__main__":
    main()
