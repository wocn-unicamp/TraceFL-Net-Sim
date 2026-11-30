"""
fl_common.py - shared helpers for the JISA analysis scripts (leaf-sync/plots).

Single source of truth for:
  * where the data live (LEAF traces tracked in git under traces/)
  * reading LEAF sys/stat CSV files
  * the shifted log-normal (mixture) model: CDF, PDF, truncated CDF, sampling
  * the right-truncation rule used everywhere: samples above U are REJECTED
    and redrawn, i.e. samples follow X | X <= U  (CDF F(x)/F(U))
  * processing-capacity profiles used in the Monte Carlo analysis
  * parameter files (JSON) written by the fit scripts and read by all others
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SYS_DIR = os.path.join(REPO, "traces", "sys")              # LEAF system traces (git-tracked)
STAT_DIRS = [                                              # searched in this order
    os.path.join(HERE, "..", "results_backup", "stat"),    # local copy used for the published Figs. 9-10
    os.path.join(HERE, "..", "results", "stat"),           # 30-client mini-batch runs
    os.path.join(REPO, "traces", "stat"),                  # git-tracked copy
]
PARAMS_DIR = os.path.join(HERE, "params")
FIG_DIR = os.path.join(HERE, "figures", "paper")
TAB_DIR = os.path.join(HERE, "tables")

# ----------------------------------------------------------------------------- constants
SYS_COLS = ["client_id", "round_number", "hierarchy", "num_samples", "set",
            "bytes_read", "bytes_written", "flops"]
# model-update size = bytes_written in the LEAF traces (float32 parameters)
MODEL_BYTES = {"femnist": 26_414_840,      # CNN, 62 output classes, 6,603,710 params
               "shakespeare": 3_271_488}   # 2x256 LSTM, vocab 80, 817,872 params
BETAS = [1.0, 0.9, 0.8, 0.6, 0.5, 0.4, 0.2]
# Target accuracy (%) of Tables 5-6, drawn as the dotted line of Figs. 9-10 (scripts 5 and 7).
# Change it here and rerun 5_ and 7_ so that the figures and the tables use the same target.
TARGETS = {"femnist": 65, "shakespeare": 45}
FIT_CLIENTS = {"femnist": {1.0: 50, "minibatch": 20},      # traces used to fit Table 3
               "shakespeare": {1.0: 20, "minibatch": 20}}  # traces used to fit Table 2


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


# ----------------------------------------------------------------------------- LEAF files
def sys_trace_path(dataset, beta, clients=None, sys_dir=SYS_DIR):
    if clients is None:
        clients = FIT_CLIENTS[dataset][1.0 if beta == 1.0 else "minibatch"]
    name = (f"sys_metrics_{dataset}_fedavg_c_{clients}_e_1.csv" if beta == 1.0
            else f"sys_metrics_{dataset}_minibatch_c_{clients}_mb_{beta}.csv")
    return os.path.join(sys_dir, name)


def load_flops(path, verbose=True):
    """
    Per-(client, round) FLOP demand. LEAF sys files have NO header row.
    Rows whose client id belongs to the other dataset are dropped (FEMNIST ids look
    like 'f0123_45'): traces/sys/sys_metrics_femnist_minibatch_c_20_mb_0.9.csv
    contains 10 Shakespeare rows appended to round 1.
    """
    df = pd.read_csv(path, header=None, names=SYS_COLS)
    is_fem = df["client_id"].astype(str).str.match(r"^f\d{4}_\d{2}$")
    keep = is_fem if "femnist" in os.path.basename(path) else ~is_fem
    if verbose and (~keep).sum():
        print(f"   [warn] {os.path.basename(path)}: dropped {(~keep).sum()} rows from the other dataset "
              f"(rounds {sorted(df.loc[~keep, 'round_number'].unique().tolist())})")
    x = pd.to_numeric(df.loc[keep, "flops"], errors="coerce").to_numpy(float)
    return x[np.isfinite(x) & (x > 0)]


def ks_statistic(x, cdf_values_sorted=None, p=None, truncated=False):
    """Two-sided one-sample KS distance D = sup|F_n - F| (same as scipy.stats.kstest)."""
    xs = np.sort(np.asarray(x, float)); n = xs.size
    F = cdf_values_sorted if cdf_values_sorted is not None else model_cdf(xs, p, truncated=truncated)
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - F), np.max(F - (i - 1) / n)))


def stat_path(dataset, beta, clients, stat_dirs=None):
    """Find a LEAF stat file under the naming conventions used in this project."""
    stat_dirs = stat_dirs or STAT_DIRS
    if beta == 1.0:
        tags = [f"fedavg_c_{clients}_e_1", f"minibatch_c_{clients}_mb_1"]
    else:
        tags = [f"minibatch_c_{clients}_mb_{beta}"]
    prefixes = ["shakespeare_"] if dataset == "shakespeare" else ["", "femnist_"]
    for d in stat_dirs:
        for t in tags:
            for p in prefixes:
                f = os.path.join(d, f"stat_metrics_{p}{t}.csv")
                if os.path.isfile(f):
                    return os.path.abspath(f)
    return None


def accuracy_curve(path):
    """Unweighted mean test accuracy (%) per evaluated round (same as Figs. 9-10)."""
    df = pd.read_csv(path)
    df["round_number"] = pd.to_numeric(df["round_number"], errors="coerce")
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    s = df[df["set"] == "test"].groupby("round_number")["accuracy"].mean().sort_index()
    return s * 100.0 if s.max() <= 1.001 else s


def rounds_to_target(curve, target_pct):
    """First evaluated round whose mean test accuracy is >= target (None if never)."""
    hit = curve[curve >= target_pct]
    return int(hit.index[0]) if len(hit) else None


# ----------------------------------------------------------------------------- model
def mixture_cdf(x, w, mu, sigma, loc):
    x = np.asarray(x, float)
    F = np.zeros_like(x)
    m = x > loc
    if np.any(m):
        z = np.log(x[m] - loc)
        for wi, mi, si in zip(w, mu, sigma):
            F[m] += wi * stats.norm.cdf((z - mi) / si)
    return np.clip(F, 0.0, 1.0)


def mixture_pdf(x, w, mu, sigma, loc):
    x = np.asarray(x, float)
    f = np.zeros_like(x)
    m = x > loc
    if np.any(m):
        u = x[m] - loc
        for wi, mi, si in zip(w, mu, sigma):
            f[m] += wi * stats.norm.pdf((np.log(u) - mi) / si) / (u * si)
    return f


def mixture_quantile(q, w, mu, sigma, loc, hi=1e12):
    lo = loc
    while mixture_cdf([hi], w, mu, sigma, loc)[0] < q:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mixture_cdf([mid], w, mu, sigma, loc)[0] < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def truncated_cdf(x, p):
    """CDF of X | X <= U."""
    F = mixture_cdf(x, p["w"], p["mu_log"], p["sigma_log"], p["loc"])
    FU = mixture_cdf([p["upper_trunc"]], p["w"], p["mu_log"], p["sigma_log"], p["loc"])[0]
    out = np.clip(F / max(FU, 1e-300), 0.0, 1.0)
    out[np.asarray(x, float) >= p["upper_trunc"]] = 1.0
    return out


def model_cdf(x, p, truncated=True):
    if truncated and p.get("upper_trunc") is not None:
        return truncated_cdf(x, p)
    return mixture_cdf(x, p["w"], p["mu_log"], p["sigma_log"], p["loc"])


def sample_demand(p, size, rng, rule="reject", return_component=False):
    """
    Algorithms 1-2 with explicit truncation.
      rule='reject' (default): redraw every sample above U  ->  X | X <= U
      rule='clip'            : min(x, U)                     (sensitivity only)
      rule='none'            : no truncation                 (sensitivity only)
    """
    w = np.asarray(p["w"], float); w = w / w.sum()
    mu = np.asarray(p["mu_log"], float); sg = np.asarray(p["sigma_log"], float)
    U = p.get("upper_trunc")
    shape = (size,) if np.isscalar(size) else tuple(size)
    n = int(np.prod(shape))

    def draw(k):
        j = rng.choice(len(w), size=k, p=w)
        return p["loc"] + np.exp(rng.normal(mu[j], sg[j])), j

    x, comp = draw(n)
    if U is not None and rule == "reject":
        bad = x > U
        while bad.any():
            x[bad], comp[bad] = draw(int(bad.sum()))
            bad = x > U
    elif U is not None and rule == "clip":
        x = np.minimum(x, U)
    elif rule not in ("none", "reject", "clip"):
        raise ValueError(rule)
    x = x.reshape(shape); comp = comp.reshape(shape)
    return (x, comp) if return_component else x


# ----------------------------------------------------------------------------- capacities
# BASE (single-core) capacity profiles, GFLOP/s. Same bimodal profile and limits as the
# network-simulation traces (traces/convert_flops_to_trace.py: modes 0.5/1.5, std 0.12,
# limits [0.20, 1.80]); every profile is truncated to [CAP_MIN, CAP_MAX] by rejection.
CAPACITY_PROFILES = {
    "dirac":       lambda rng, k: np.full(k, 1.0),
    "gaussian":    lambda rng, k: rng.normal(1.0, 0.2, k),
    "exponential": lambda rng, k: rng.exponential(1.0, k),
    "bimodal":     lambda rng, k: np.where(rng.random(k) < 0.5, rng.normal(0.5, 0.12, k), rng.normal(1.5, 0.12, k)),
    "lognormal":   lambda rng, k: rng.lognormal(0.0, 0.35, k),
    "weibull":     lambda rng, k: rng.weibull(2.0, k),
    "beta":        lambda rng, k: rng.beta(2.0, 5.0, k) * 2.0,
}
CAP_MIN, CAP_MAX = 0.20, 1.80

# Amdahl's law (same values as traces/convert_flops_to_trace.py and Table 4 of the paper):
#   S_d = 1 / ((1 - p_d) + p_d / N_c),   effective capacity = base capacity x S_d
AMDAHL_CORES = 4
AMDAHL_P = {"femnist": 0.95, "shakespeare": 0.4}


def amdahl_speedup(dataset, enabled=True, cores=AMDAHL_CORES):
    """S_FEMNIST = 3.478, S_Shakespeare = 1.429 with 4 cores; 1.0 when disabled."""
    if not enabled:
        return 1.0
    p = AMDAHL_P[dataset]
    return 1.0 / ((1.0 - p) + p / cores)


def sample_effective_capacities(profile, size, rng, dataset, amdahl=True):
    """Base capacity drawn from the profile (limits applied to the base), times S_d."""
    return sample_capacities(profile, size, rng) * amdahl_speedup(dataset, amdahl)


def sample_capacities(profile, size, rng):
    """BASE (single-core) capacities in GFLOP/s."""
    shape = (size,) if np.isscalar(size) else tuple(size)
    n = int(np.prod(shape)); out = np.empty(n); filled = 0
    gen = CAPACITY_PROFILES[profile]
    while filled < n:
        v = gen(rng, max(2 * (n - filled), 1024))
        v = v[(v >= CAP_MIN) & (v <= CAP_MAX)][: n - filled]
        out[filled:filled + v.size] = v; filled += v.size
    return out.reshape(shape)


# ----------------------------------------------------------------------------- params I/O
def params_path(dataset, beta):
    tag = "cnn" if dataset == "femnist" else "lstm"
    return os.path.join(PARAMS_DIR, f"{tag}_beta_{beta}.json")


def write_params(path, p):
    ensure_dir(os.path.dirname(path))
    clean = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)


def read_params(dataset, beta):
    path = params_path(dataset, beta)
    if not os.path.isfile(path):
        script = "2_fit_cnn_lognormal_mixture.py" if dataset == "femnist" else "1_fit_lstm_lognormal.py"
        raise FileNotFoundError(f"{path} not found - run {script} first")
    with open(path) as f:
        return json.load(f)
