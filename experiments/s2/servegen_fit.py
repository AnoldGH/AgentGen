"""Fit a *best-case* ServeGen ClientPool to a unified-schema trace, then generate
through upstream ServeGen (third_party/ServeGen @ d70c8b2).

ServeGen ships pre-fitted Alibaba clients but no fitting code, so we reimplement
the procedure described in the paper (Xiang et al., NSDI'26):

* Arrival (paper §3.1, repo trace CSVs): per client and per 600 s window we store
  the rate (requests/s), the CV of inter-arrival times, and an arrival pattern
  chosen between Gamma and Weibull.  The choice is made by the KS statistic, as in
  Fig. 1(d) of the paper (equal n, so a smaller statistic means a larger p-value).
  Exponential is nested in both families (shape = 1), and the repo supports only
  these two, so it is not a separate candidate.  Parameters come from MLE with
  loc = 0: Gamma by Minka's closed-form approximation, Weibull by solving its
  score equation.
* Data (repo dataset JSONs): per client and per 6 h window, the empirical PMFs of
  input_tokens and output_tokens, i.e. index = token count, as in upstream data.
  Exception: when the trace's max length exceeds 65,536 tokens (TraceLab inputs
  reach about 2M), the PMF is over bins of q = ceil((max+1)/65536) tokens, and a
  sampled bin maps back to bin*q + U{0..q-1}.  Dense per-token lists of about 1M
  entries, validated element by element upstream, are infeasible across about 10^4
  client-chunks.  At q of about 32 tokens on about 130K-token prompts the effect on
  the marginals is negligible; fairness_report measures it.
* Client granularity: `user` (ServeGen's notion of an API client), `session`
  (finest; this hands ServeGen each agent session's 600 s-resolution rate for free),
  or `aggregate` (one client; the paper's NAIVE baseline is the analogous case).

Generation calls upstream `generate_workload(pool, rate_fn, duration, seed)` with
rate_fn = the real aggregate per-window rate.  Two implementation notes:

1. Chunking.  Upstream `ClientPoolView._process_client` is O(W^2) in the number of
   windows per client, and the PMFs are dense lists up to max(in_tokens) long.  So
   we build one pool per 6 h chunk, holding only the clients active in it, and
   offset the timestamps.  Clients are independent given rate_fn, so this matches
   one monolithic call in distribution.
2. Count fidelity.  Upstream draws n = ceil(rate*W) IATs, rescales them to sum to
   exactly W, and keeps only timestamps < ts + W.  The last arrival therefore sits
   on the window boundary and is usually dropped.  A window that really had one
   request then produces none, which matters for sparse agentic clients.  With
   `count_mode="match_counts"` (the default, i.e. best case) we set the stored rate
   so that upstream emits the real count; this is verified in `selftest()`.
   `count_mode="rate"` stores n/W exactly as the released data does.

With `label_clients=True` each client is generated through its own one-client pool,
which is again distributionally identical.  This keeps a client id on each output
request (upstream output has no client column) so the conversation-aware
augmentation can stay within a client.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from experiments.s2.common import SCHEMA_COLS, import_servegen, ks_1samp_stat, ks_2samp_stat

WINDOW = 600
DATA_WINDOW = 6 * 3600
PMF_MAX_BINS = 65536  # cap on PMF length; longer supports are binned (see fit())
MIN_IAT_ZERO = 1e-3  # s; ties (e.g. parallel subagents) are clipped to this before fitting


# ---------------------------------------------------------------------------
# Arrival-pattern fitting
# ---------------------------------------------------------------------------
def _gamma_mle(x):
    m = x.mean()
    s = math.log(m) - np.log(x).mean()
    if s <= 1e-12:
        return 1e6, m / 1e6
    a = (3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
    return a, m / a


def _weibull_mle(x):
    lx = np.log(x)
    mlx = lx.mean()
    xs = x / x.max()  # scale-free for numerical stability
    lxs = np.log(xs)

    def score(k):
        xk = xs ** k
        return (xk * lxs).sum() / xk.sum() - 1.0 / k - lxs.mean()
    lo, hi = 0.02, 50.0
    try:
        if score(lo) > 0:
            k = lo
        elif score(hi) < 0:
            k = hi
        else:
            k = optimize.brentq(score, lo, hi, xtol=1e-6)
    except Exception:  # noqa: BLE001
        k = 1.0
    lam = (np.mean(x ** k)) ** (1.0 / k)
    _ = mlx
    return k, lam


def _weibull_shape_for_cv(cv):
    from scipy.special import gammaln

    def f(lk):
        k = math.exp(lk)
        r = math.exp(gammaln(1 + 2 / k) - 2 * gammaln(1 + 1 / k)) - 1
        return math.sqrt(max(r, 0)) - cv
    try:
        return math.exp(optimize.brentq(f, math.log(0.05), math.log(50)))
    except ValueError:
        return 0.05 if cv > 1 else 50.0


def fit_iat_pattern(iats: np.ndarray, shape_mode: str = "mle") -> dict:
    """Return ServeGen-style {'cv', 'pat', 'ks_gamma', 'ks_weibull', 'n_iat'}.

    shape_mode="mle": maximum-likelihood shape (paper-faithful).
    shape_mode="cv":  shape moment-matched to the window's empirical CV.  Upstream
    sampling uses only pat=(shape, scale) and ignores the stored `cv`, and MLE on
    small heavy-tailed windows under-reproduces CV, so this is the more charitable
    best case for the CV metric.  Selection between Gamma and Weibull stays by KS.
    """
    x = np.maximum(np.asarray(iats, float), MIN_IAT_ZERO)
    n = len(x)
    if n < 2:
        # Not enough IATs for a fit: Poisson default (Gamma shape 1).
        mean = x.mean() if n else 1.0
        return dict(cv=1.0, pat=("Gamma", (1.0, float(mean))), ks_gamma=np.nan,
                    ks_weibull=np.nan, n_iat=n, chosen="default")
    cv = float(x.std() / x.mean())
    if shape_mode == "cv" and cv > 0:
        a = 1.0 / cv ** 2
        sc = x.mean() / a
        k = _weibull_shape_for_cv(cv)
        lam = x.mean() / math.gamma(1 + 1 / k)
    else:
        a, sc = _gamma_mle(x)
        k, lam = _weibull_mle(x)
    ksg = ks_1samp_stat(x, lambda v: stats.gamma.cdf(v, a, 0, sc))
    ksw = ks_1samp_stat(x, lambda v: stats.weibull_min.cdf(v, k, 0, lam))
    if ksg <= ksw:
        pat, chosen = ("Gamma", (float(a), float(sc))), "Gamma"
    else:
        pat, chosen = ("Weibull", (float(k), float(lam))), "Weibull"
    return dict(cv=cv, pat=pat, ks_gamma=float(ksg), ks_weibull=float(ksw), n_iat=n, chosen=chosen)


# ---------------------------------------------------------------------------
# Model container
# ---------------------------------------------------------------------------
@dataclass
class ServeGenFit:
    client_key: str
    t0: float
    duration: int
    window: int
    data_window: int
    count_mode: str
    # cid -> {window_ts(rel): (n, rate, cv, pat)}
    trace: dict = field(default_factory=dict)
    # cid -> {data_ts(rel): (in_values, out_values)}
    data: dict = field(default_factory=dict)
    rate_fn: dict = field(default_factory=dict)  # window_ts(rel) -> aggregate rate
    fit_log: pd.DataFrame | None = None
    source: str = ""
    q_in: int = 1   # PMF bin width (tokens) for input_tokens
    q_out: int = 1  # ... and output_tokens


def _client_series(df: pd.DataFrame, client_key: str) -> pd.Series:
    if client_key == "user":
        return df["client_id"].astype(str)
    if client_key == "session":
        return df["session_id"].astype(str)
    if client_key == "aggregate":
        return pd.Series("all", index=df.index)
    raise ValueError(client_key)


def _stored_rate(n: int, window: int, count_mode: str) -> float:
    if count_mode == "rate":
        return n / window
    # match_counts: upstream draws ceil(rate*W) arrivals and drops the one that lands
    # on the window end, so ask for n+1 (minus a hair so that float error cannot make
    # ceil() round up to n+2).
    return (n + 1 - 1e-6) / window


def fit(df: pd.DataFrame, client_key: str = "user", window: int = WINDOW,
        data_window: int = DATA_WINDOW, count_mode: str = "match_counts",
        shape_mode: str = "cv") -> ServeGenFit:
    d = df[df["t_abs"].notna()].copy()
    if d.empty:
        raise ValueError("ServeGen fit needs absolute timestamps (t_abs)")
    t0 = float(d["t_abs"].min())
    d["_t"] = d["t_abs"].astype(float) - t0
    duration = int(math.ceil((d["_t"].max() + 1e-6) / window) * window)
    d["_c"] = _client_series(d, client_key).to_numpy()
    d["_w"] = (d["_t"] // window).astype(int) * window
    d["_dw"] = (d["_t"] // data_window).astype(int) * data_window
    m = ServeGenFit(client_key, t0, duration, window, data_window, count_mode,
                    source=str(d["source"].iloc[0]))
    m.q_in = max(1, int(math.ceil((int(d["in_tokens"].max()) + 1) / PMF_MAX_BINS)))
    m.q_out = max(1, int(math.ceil((int(d["out_tokens"].max()) + 1) / PMF_MAX_BINS)))
    logs = []
    for (c, w), g in d.groupby(["_c", "_w"], sort=True):
        ts = np.sort(g["_t"].to_numpy())
        f = fit_iat_pattern(np.diff(ts), shape_mode)
        n = len(ts)
        m.trace.setdefault(c, {})[int(w)] = (n, _stored_rate(n, window, count_mode), f["cv"], f["pat"])
        logs.append(dict(client=c, window=int(w), n=n, cv=f["cv"], chosen=f["chosen"],
                         ks_gamma=f["ks_gamma"], ks_weibull=f["ks_weibull"]))
    for (c, dw), g in d.groupby(["_c", "_dw"], sort=True):
        m.data.setdefault(c, {})[int(dw)] = (
            g["in_tokens"].astype(int).to_numpy() // m.q_in,
            g["out_tokens"].astype(int).to_numpy() // m.q_out)
    counts = d.groupby("_w").size()
    for w in range(0, duration, window):
        n = int(counts.get(w, 0))
        m.rate_fn[w] = n / window
    m.fit_log = pd.DataFrame(logs)
    return m


def _pmf(values: np.ndarray) -> list:
    p = np.bincount(np.maximum(values, 0)).astype(float)
    p /= p.sum()
    return p.tolist()


def _chunk_pool(m: ServeGenFit, c0: int, c1: int, clients=None):
    """Build an upstream ClientPool (and its rate_fn) for [c0, c1)."""
    Category, Client, ClientPool, _ = import_servegen()
    wts = list(range(c0, c1, m.window))
    rel = [w - c0 for w in wts]
    cl = []
    agg_rate = {}
    for cid in (clients if clients is not None else m.trace.keys()):
        tr = m.trace[cid]
        active = [w for w in wts if w in tr]
        if not active:
            continue
        trace = {}
        for w, r in zip(wts, rel):
            if w in tr:
                n, rate, cv, pat = tr[w]
                trace[r] = {"rate": rate, "cv": cv, "pat": pat}
                agg_rate[r] = agg_rate.get(r, 0.0) + rate
            else:
                trace[r] = None
        dataset = {}
        for dw, (iv, ov) in sorted(m.data[cid].items()):
            if c0 <= dw < c1:
                dataset[dw - c0] = {"input_tokens": _pmf(iv), "output_tokens": _pmf(ov)}
        cl.append(Client(client_id=len(cl), trace=trace, dataset=dataset))
    if not cl:
        return None, None, []
    pool = ClientPool.from_clients(Category.LANGUAGE, "agentgen-fit", cl)
    if m.count_mode == "match_counts":
        # Sum of stored client rates, so each client's target equals its own rate.
        rate_fn = {r: agg_rate.get(r, 0.0) for r in rel}
    else:
        rate_fn = {r: m.rate_fn[w] for w, r in zip(wts, rel)}
    ids = [cid for cid in (clients if clients is not None else m.trace.keys())
           if any(w in m.trace[cid] for w in wts)]
    return pool, rate_fn, ids


def generate(m: ServeGenFit, seed: int = 0, label_clients: bool = False) -> pd.DataFrame:
    """Generate a workload of the fitted duration via upstream generate_workload."""
    _, _, _, generate_workload = import_servegen()
    recs = []
    active: dict = {}
    for cid, tr in m.trace.items():
        for ck in {w // m.data_window for w in tr}:
            active.setdefault(ck, []).append(cid)
    for k, c0 in enumerate(range(0, m.duration, m.data_window)):
        c1 = min(c0 + m.data_window, m.duration)
        act = active.get(c0 // m.data_window, [])
        if not act:
            continue
        groups = [[cid] for cid in act] if label_clients else [act]
        for j, grp in enumerate(groups):
            pool, rate_fn, ids = _chunk_pool(m, c0, c1, grp)
            if pool is None:
                continue
            reqs = generate_workload(pool, rate_fn, duration=c1 - c0,
                                     seed=(seed * 1_000_003 + k * 7919 + j) % (2**31 - 1))
            lab = ids[0] if label_clients else None
            for r in reqs:
                recs.append((r.timestamp + c0, r.data["input_tokens"], r.data["output_tokens"], lab))
    out = pd.DataFrame(recs, columns=["_t", "in_tokens", "out_tokens", "_client"])
    out = out.sort_values("_t", kind="stable").reset_index(drop=True)
    # Undo PMF binning: bin index -> token count, uniform within the bin (seeded).
    jr = np.random.default_rng(seed + 12345)
    for col, q in (("in_tokens", m.q_in), ("out_tokens", m.q_out)):
        if q > 1:
            out[col] = out[col].to_numpy(np.int64) * q + jr.integers(0, q, len(out))
    return to_unified(out, m, label_clients)


def to_unified(raw: pd.DataFrame, m: ServeGenFit, label_clients: bool) -> pd.DataFrame:
    """ServeGen output -> unified schema.  Everything ServeGen does not model is null."""
    n = len(raw)
    df = pd.DataFrame({c: pd.Series([None] * n, dtype=object) for c in SCHEMA_COLS})
    df["source"] = f"servegen_fit[{m.source}|client={m.client_key}]"
    df["client_id"] = raw["_client"].astype(object) if label_clients else None
    df["kind"] = "unknown"
    df["t_abs"] = raw["_t"].to_numpy(float) + m.t0
    df["in_tokens"] = raw["in_tokens"].astype(int).to_numpy()
    df["out_tokens"] = raw["out_tokens"].astype(int).to_numpy()
    df["req_idx"] = np.arange(n)  # = upstream request_id
    return df


# ---------------------------------------------------------------------------
# Convenience API for other sections (Section 3 uses this as ladder rung G0)
# ---------------------------------------------------------------------------
def _retile(m: ServeGenFit, duration_s: float, rate_scale: float) -> ServeGenFit:
    """Map the fitted windows onto [0, duration_s), repeating the fitted period
    cyclically if needed, and multiply every stored client rate by rate_scale."""
    P = int(math.ceil(m.duration / m.data_window) * m.data_window)  # whole 6 h chunks
    dur = int(math.ceil(duration_s / m.window) * m.window)
    m2 = ServeGenFit(m.client_key, m.t0, dur, m.window, m.data_window, m.count_mode, source=m.source,
                     q_in=m.q_in, q_out=m.q_out)
    for cid, tr in m.trace.items():
        out = {}
        for k in range(int(math.ceil(dur / P))):
            for w, (n, rate, cv, pat) in tr.items():
                w2 = w + k * P
                if w2 < dur:
                    out[w2] = (n, rate * rate_scale, cv, pat)
        if out:
            m2.trace[cid] = out
            m2.data[cid] = {dw + k * P: v for k in range(int(math.ceil(dur / P)))
                            for dw, v in m.data[cid].items() if dw + k * P < dur}
    for w in range(0, dur, m.window):
        m2.rate_fn[w] = m.rate_fn.get(w % P, 0.0) * rate_scale
    return m2


def fit_and_generate(train_df: pd.DataFrame, duration_s: float, n_requests: int,
                     seed: int = 0, t0: float = 0.0, client_key: str = "user") -> pd.DataFrame:
    """Best-case ServeGen as a black-box generator (unified schema out).

    Exact behaviour:
    1. `fit(train_df, client_key)` with the defaults of this module: client = user
       (`client_id`), 600 s windows with rate, CV and a KS-selected Gamma/Weibull whose
       shape is CV-matched, and per-6 h empirical in/out PMFs.  Needs `t_abs`.
    2. The fitted window sequence (aligned to the train trace's first request, padded
       to whole 6 h chunks) is laid onto [0, duration_s).  It is truncated if shorter
       than the train span, and repeated cyclically if longer.  So the output keeps
       the train trace's diurnal/rate shape and per-client mix; nothing is resampled.
    3. All client rates are scaled by one factor f (the upstream rate_fn
       semantics), starting from f = n_requests / (expected count) and refined up to
       4 times.  Then a uniformly random subset of exactly `n_requests` is kept.  If
       even the largest f falls short, the output has fewer rows, and a warning is
       printed.
    4. Generation goes through upstream `generate_workload` (third_party/ServeGen @
       d70c8b2), chunked per 6 h, with `label_clients=True`, so `client_id` holds
       the (train) client each request came from.
    Output: `t_abs` = t0 + generated timestamp; `in_tokens` / `out_tokens` sampled
    from the PMFs (note: comonotone within a client window, the upstream
    shared-uniform behaviour); `kind`="unknown"; `req_idx` = arrival order; and
    `source` = "servegen_fit[...]".  session_id, hash_ids, gaps, tools, etc. are null:
    ServeGen does not model them.  Use experiments/s2/augment.py to add
    pseudo-sessions and prefix chains.
    """
    m = fit(train_df, client_key)
    base = sum(n for tr in m.trace.values() for (n, *_ ) in tr.values())
    P = math.ceil(m.duration / m.data_window) * m.data_window
    expected = max(base * duration_s / P, 1.0)
    f = n_requests / expected
    gen = None
    for _ in range(5):
        gen = generate(_retile(m, duration_s, f), seed=seed, label_clients=True)
        gen = gen[gen["t_abs"] - m.t0 < duration_s]
        if len(gen) >= n_requests:
            break
        f *= 1.05 * n_requests / max(len(gen), 1)
    if len(gen) > n_requests:
        gen = gen.sample(n=n_requests, random_state=seed).sort_values("t_abs", kind="stable")
    elif len(gen) < n_requests:
        print(f"[fit_and_generate] warning: produced {len(gen)} < {n_requests} requests")
    gen = gen.reset_index(drop=True)
    gen["t_abs"] = gen["t_abs"] - m.t0 + t0
    gen["req_idx"] = np.arange(len(gen))
    return gen


# ---------------------------------------------------------------------------
# Fairness checks: does the fit match what ServeGen claims to model?
# ---------------------------------------------------------------------------
def fairness_report(real: pd.DataFrame, gen: pd.DataFrame, window: int = WINDOW) -> dict:
    from experiments.s2.common import window_rate_cv
    t0 = float(real["t_abs"].min())
    dur = float(max(real["t_abs"].max(), gen["t_abs"].max()) - t0 + 1e-6)
    rr, cr = window_rate_cv(real["t_abs"].to_numpy(float), window, t0, dur)
    rg, cg = window_rate_cv(gen["t_abs"].to_numpy(float), window, t0, dur)
    both = ~np.isnan(cr) & ~np.isnan(cg)
    out = {
        "n_real": int(len(real)), "n_gen": int(len(gen)),
        "rate_rel_err_total": float(abs(len(gen) - len(real)) / len(real)),
        "rate_window_corr": float(np.corrcoef(rr, rg)[0, 1]) if rr.std() > 0 else float("nan"),
        "rate_window_mape": float(np.mean(np.abs(rg - rr)[rr > 0] / rr[rr > 0])),
        "cv_window_median_real": float(np.nanmedian(cr)), "cv_window_median_gen": float(np.nanmedian(cg)),
        "cv_window_ks": float(ks_2samp_stat(cr, cg)),
        "cv_window_corr": float(np.corrcoef(cr[both], cg[both])[0, 1]) if both.sum() > 2 else float("nan"),
    }
    for col in ["in_tokens", "out_tokens"]:
        a, b = real[col].astype(float), gen[col].astype(float)
        out[f"{col}_ks"] = float(ks_2samp_stat(a, b))
        out[f"{col}_w1_rel"] = float(stats.wasserstein_distance(a, b) / a.mean())
        out[f"{col}_median_real"] = float(a.median())
        out[f"{col}_median_gen"] = float(b.median())
    out["spearman_in_out_real"] = float(stats.spearmanr(real["in_tokens"], real["out_tokens"]).statistic)
    out["spearman_in_out_gen"] = float(stats.spearmanr(gen["in_tokens"], gen["out_tokens"]).statistic)
    return out


def within_window_rank_corr(gen: pd.DataFrame, window: int = WINDOW, min_n: int = 10) -> pd.DataFrame:
    """Spearman(in, out) inside each (client, 600 s window) of *generated* output.
    Tests the shared-uniform quirk in upstream `_sample_data_batch`.  Needs client
    labels (label_clients=True), or a single-client fit."""
    g = gen.copy()
    g["_w"] = ((g["t_abs"] - g["t_abs"].min()) // window).astype(int)
    g["_c"] = g["client_id"].fillna("all")
    rows = []
    for (c, w), x in g.groupby(["_c", "_w"]):
        if len(x) >= min_n and x["in_tokens"].nunique() > 1 and x["out_tokens"].nunique() > 1:
            rows.append(dict(client=c, window=w, n=len(x),
                             rho=stats.spearmanr(x["in_tokens"], x["out_tokens"]).statistic))
    return pd.DataFrame(rows)


def selftest():
    """Count fidelity + shared-uniform quirk on a synthetic trace."""
    from experiments.s2.synth import make_synthetic
    real = make_synthetic(n_users=8, days=1.0, seed=1)
    for mode in ["rate", "match_counts"]:
        m = fit(real, "user", count_mode=mode)
        gen = generate(m, seed=0, label_clients=True)
        rep = fairness_report(real, gen)
        print(mode, {k: round(v, 4) if isinstance(v, float) else v for k, v in rep.items()
                     if k.startswith(("n_", "rate", "spearman", "in_tokens_ks", "out_tokens_ks"))})
    wr = within_window_rank_corr(gen)
    print("within-(client,window) Spearman(in,out) of generated:",
          wr["rho"].describe().round(4).to_dict() if len(wr) else "n/a")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--parquet")
    ap.add_argument("--client", default="user", choices=["user", "session", "aggregate"])
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.selftest or not a.parquet:
        selftest()
    else:
        real = pd.read_parquet(a.parquet)
        m = fit(real, a.client)
        gen = generate(m, a.seed)
        print(fairness_report(real, gen))
        if a.out:
            gen.to_parquet(a.out)
