"""W3: the call sequence of a session, generated from its feature vector ``x_s``.

    model = fit_calls(train_df)                 # unified per-request frame (TraceLab)
    calls = model.generate(x_s, rng)            # list[Call]; no hash_ids, no spawns
    model.to_yaml(path)                         # every choice, parameter, n and goodness of fit

``x_s`` is a mapping with the names of ``phi.FEATURES`` (a dict, or a row of
``phi.session_features``). The generated sequence REALIZES its ``x_s``: features recomputed by
``phi.session_features`` from the generated session match the input (tolerances: ``TOLERANCE``,
tested in ``tests/sessions/test_calls.py``, measured in ``experiments/sessions/CALLS_NOTES.md``).

Model (see CALLS_NOTES.md for the evidence behind each choice)
---------------------------------------------------------------
structure     turn lengths = 1 + Multinomial(calls - turns, p), p ~ Dirichlet(alpha_T) with the
              first turn's weight multiplied by b_T (alpha, b per turns bucket). First call of a
              turn is ``user``, the others ``tool_result``.
tools         every non-final call of a turn invokes tools (97% in TraceLab); the per-category
              counts are the largest-remainder rounding of the requested shares; the order is a
              sticky urn (repeat the previous category with probability ``tool_stick``).
new tokens    new = (median + 1) * r - 1. ``design="pooled"``: r from a pooled residual table by
              trigger (user: turn-number bucket; tool result: category of the tool that produced
              it x position in the turn) x level of the session median x provider, consecutive draws coupled by a Gaussian AR(1) copula
              (``ar=False`` -> independent). ``design="knn"``: r resampled from the residuals of
              the ``k`` training sessions nearest to x_s. Either way the residuals are
              renormalized so that the session median is the requested one.
output        out = (median + 1) * r - 1, r by "last call of its turn" or not; same two designs.
gaps          tool wait by category of the tool x level of the session's median wait; human pause
              by level of the session's median pause; each its own residual table, renormalized
              to the requested medians. So that the session lasts ``duration_s`` the tail of the
              human pauses above their median is tempered by an exponent theta; then latency is
              rescaled, then the tail of the tool waits.
latency       by provider x output-length bucket (no feature constrains it).
context       prompt_0 = first_prompt; prompt grows by ``new``; rare non-compaction rewrites
              (rate by provider x session length; 1.2% of TraceLab calls but 16% of its cache
              misses; 25% of Copilot-Azure calls and 47% of its misses). (ratio, kept share)
              pairs are resampled jointly given the session's cacheable_share; a rewrite's new tokens = prompt - kept prefix, often 0,
              and count toward the session median like any other call.
compaction    a hazard in context utilization u = prompt / W_ref (W_ref: 200K anthropic, 272K
              openai), estimated like a life table: h(u) = compactions triggered in the bin /
              runs at risk in the bin, per provider and per "already used an extended window".
              A run draws its trigger from that hazard. When x_s gives the number of compactions
              the session's effective window (a latent scale c on the triggers) is moved to the
              value nearest 1 that yields exactly that number. ``compaction="hazard"`` ignores the
              requested number and lets the hazard run free (c = 1): this is the calibration
              check. The prompt after a compaction is ratio x the prompt before (empirical ratio).

Named families are used where they pass KS <= 0.05 (``KS_TOL``), empirical quantile tables
otherwise; ``to_yaml`` records which.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import gammaln, ndtr, ndtri
from scipy.stats import beta as _beta
from scipy.stats import kstest

from ..gen.common import COMPACT_DROP, COMPACT_MIN_CTX
from . import phi
from .types import Call

# ------------------------------------------------------------------------------ constants
CATS = list(phi.TOOL_CATEGORIES)            # agent, exec, edit, read, other
NONE_CAT = len(CATS)                        # index of "the previous call invoked no tool"
W_REF = {0: 200_000.0, 1: 272_000.0, 2: 200_000.0}   # provider index (2 = unknown/pooled) -> reference window
EXT_AT = 1.05                               # a session that exceeded 1.05 W_ref uses an extended window
HAZ_DU = 0.02                               # utilization bin of the hazard table
HAZ_NB = 260                                # bins: u in [0, 5.2)
HAZ_MIN_RISK = 10                           # bins with fewer runs at risk get hazard 0
KS_TOL = 0.05
MIN_STRATUM = 200                           # thinner strata fall back to their parent
NEW_EPS, OUT_EPS, GAP_EPS, LAT_EPS = 1.0, 1.0, 0.01, 1e-3
STEP_EDGES = [4, 6, 10]                     # position in turn: 2-3, 4-5, 6-9, 10+
TURN_EDGES = [2, 5]                         # turn number (0-based): 1, 2-4, 5+
OUT_MED_EDGES = [100, 200, 400, 1000]       # session median of output tokens
CS_EDGES = [0.8, 0.9, 0.95]                 # cacheable_share of the session, for the kept share of a rewrite
CALLS_EDGES = [20, 100]                     # calls per session, for the rewrite rate
MED_EDGES = [500, 1000, 2000, 5000, 10000, 20000]         # session median of new tokens: the residual tail narrows as it grows
MED_NAMES = ("<500", "500-1000", "1000-2000", "2000-5000", "5000-10000", "10000-20000", ">20000")
NEW_PER_MED = 3 + 6 * 4                     # strata per median level: 3 turn numbers + 6 categories x 4 positions
TW_EDGES =[0.05, 0.2, 1.0, 5.0]            # session median tool wait (s)
HP_EDGES = [60.0, 300.0]                    # session median human pause (s)
OUT_EDGES = [50, 150, 400, 1000, 3000]      # output tokens, for latency
T_EDGES = [3, 5, 10, 30]                    # turns: 2, 3-4, 5-9, 10-29, 30+
THETA_HARD = (0.0, 4.0)
REJECT_TRIES = 20
THETA_UP = 1.5                              # largest tail exponent used to reach a requested compaction count
#   (scaling the window instead of raising the tail was tried: in-sample prompt W1 0.056 against 0.034)
LAT_SCALE = (0.1, 10.0)
LEVELS = np.unique(np.concatenate([np.linspace(0.0, 1.0, 201),
                                   [0.001, 0.002, 0.003, 0.997, 0.998, 0.999, 0.9995, 0.9999]]))
KNN_COLS = ["turns", "calls", "duration_s", "new_tokens_med", "first_prompt", "out_tokens_med",
            "tool_wait_med_s", "human_pause_med_s", *phi.TOOL_SHARE, "compactions", "provider"]
_LINEAR = {*phi.TOOL_SHARE, "provider"}

#: Realization tolerance of ``generate`` (what tests assert). Exact: turns, calls, first_prompt,
#: compactions when feasible. Medians: the residuals are renormalized to the requested median, so
#: the error is the integer rounding (tokens) or float noise (seconds); a session whose number of
#: rewrites/compactions is at least half its calls cannot be controlled and is exempt.
TOLERANCE = {"turns": 0, "calls": 0, "first_prompt": 0, "new_tokens_med": 1.0, "out_tokens_med": 1.0,
             "tool_wait_med_s": 1e-6, "human_pause_med_s": 1e-6, "tool_share": "1/(2*max(calls-turns,1)) + 1e-9"
             " when the session's tool-invoking calls number calls-turns", "duration_rel": 0.01,
             "compactions": 0}


# ------------------------------------------------------------------------------ helpers
def _prov_idx(p) -> int:
    return int(p) if p == p and p is not None and int(p) in (0, 1) else 2


def _num(x, key, default=np.nan) -> float:
    v = x.get(key, default) if hasattr(x, "get") else default
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v


def _bucket(v, edges) -> np.ndarray:
    return np.digitize(v, edges)


def _new_strata(ts, turn_no, prev_cat, step, med, prov) -> np.ndarray:
    """Stratum of the new-token residual: provider x level of the session median x (user message:
    turn number | tool result: category of the tool x position in the turn)."""
    one = np.where(ts, _bucket(turn_no, TURN_EDGES),
                   len(TURN_EDGES) + 1 + prev_cat * (len(STEP_EDGES) + 1) + _bucket(step, STEP_EDGES))
    return (prov * (len(MED_EDGES) + 1) + _bucket(med, MED_EDGES)) * NEW_PER_MED + one


def _ks_lognormal(logx: np.ndarray) -> tuple:
    mu, sd = float(logx.mean()), float(max(logx.std(), 1e-9))
    return mu, sd, float(kstest(logx, "norm", args=(mu, sd)).statistic)


def _table(logx: np.ndarray) -> tuple:
    """Quantile row (log space) and its record: lognormal if KS <= KS_TOL, else empirical."""
    n = len(logx)
    if n == 0:
        return np.zeros(len(LEVELS)), {"family": "const", "n": 0}
    mu, sd, ks = _ks_lognormal(logx)
    rec = {"n": int(n), "ks_lognormal": round(ks, 4), "log_mean": round(mu, 4), "log_sd": round(sd, 4)}
    if ks <= KS_TOL and n >= 30:
        row = mu + sd * ndtri(np.clip(LEVELS, 1e-4, 1 - 1e-4))
        rec.update(family="lognormal", params={"mu": round(mu, 5), "sigma": round(sd, 5)},
                   note="sampled through its quantile table, truncated at the 0.01% / 99.99% points")
    else:
        row = np.quantile(logx, LEVELS)
        rec.update(family="empirical")
    rec["log_q01_05_25_50_75_95_99_999"] = [round(float(v), 3) for v in
                                           np.interp([.01, .05, .25, .5, .75, .95, .99, .999], LEVELS, row)]
    return row, rec


def _draw(arr: np.ndarray, strata: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse-CDF draw from rows ``strata`` of a quantile table at levels ``u`` (linear in the table's space)."""
    j = np.clip(np.searchsorted(LEVELS, u, side="right"), 1, len(LEVELS) - 1)
    w = (u - LEVELS[j - 1]) / (LEVELS[j] - LEVELS[j - 1])
    return arr[strata, j - 1] * (1 - w) + arr[strata, j] * w


def _ar_uniform(n: int, phi_ar: float, rng) -> np.ndarray:
    """n uniforms whose normal scores follow a stationary AR(1) with coefficient ``phi_ar``."""
    if n == 0:
        return np.empty(0)
    e = rng.standard_normal(n)
    if phi_ar <= 0:
        return ndtr(e)
    e[1:] *= np.sqrt(1 - phi_ar ** 2)
    return ndtr(lfilter([1.0], [1.0, -phi_ar], e))


def _order_stat_scale(vals: np.ndarray, target: float, eps: float, n_total: int | None = None,
                      below: int = 0) -> np.ndarray:
    """Rescale ``vals + eps`` so that the median of the session equals ``target``.

    ``n_total`` > len(vals) means that n_total - len(vals) further values (compactions) belong to
    the session, ``below`` of them under the median and the others above it; the order statistics
    of ``vals`` that will then be the session median are used.
    """
    m = len(vals)
    if m == 0 or target != target:
        return vals
    n_total = m if n_total is None else n_total
    s = np.sort(vals)
    lo, hi = int(np.clip((n_total - 1) // 2 - below, 0, m - 1)), int(np.clip(n_total // 2 - below, 0, m - 1))
    stat = 0.5 * (s[lo] + s[hi])
    return np.maximum((vals + eps) * ((target + eps) / (stat + eps)) - eps, 0.0)


def _round_keep_median(vals: np.ndarray, target: float, n_total: int | None = None, below: int = 0) -> np.ndarray:
    """Round to integers; the order statistics that define the median are set so that it stays ``target``."""
    out = np.rint(vals)
    m = len(vals)
    if m == 0 or target != target:
        return out
    n_total = m if n_total is None else n_total
    o = np.argsort(vals, kind="stable")
    lo, hi = int(np.clip((n_total - 1) // 2 - below, 0, m - 1)), int(np.clip(n_total // 2 - below, 0, m - 1))
    if lo == hi:
        out[o[lo]] = np.rint(target)
    else:
        a = np.floor(target)
        out[o[lo]], out[o[hi]] = a, np.rint(2 * target - a)
    # keep the order: ties created by rounding cannot move the median, larger moves are clipped
    out[o[:lo]] = np.minimum(out[o[:lo]], out[o[lo]])
    out[o[hi + 1:]] = np.maximum(out[o[hi + 1:]], out[o[hi]])
    return np.maximum(out, 0.0)


def _pivot(vals: np.ndarray, n_total: int | None = None) -> float:
    """The upper of the order statistics that define the median (see ``_order_stat_scale``)."""
    m = len(vals)
    if m == 0:
        return np.nan
    n_total = m if n_total is None else n_total
    return float(np.partition(vals, min(n_total // 2, m - 1))[min(n_total // 2, m - 1)])


def _temper(vals: np.ndarray, pivot: float, eps: float, theta: float) -> np.ndarray:
    """Raise the part of ``vals`` above ``pivot`` to the power theta (relative to the pivot).
    Values up to the pivot are untouched, so the median is."""
    if len(vals) == 0 or theta == 1.0:
        return vals
    m = pivot + eps
    y = vals + eps
    with np.errstate(over="ignore"):
        return np.where(y > m, np.minimum(m * (y / m) ** theta, 1e15), y) - eps


def _replay(P0, inc, ev_pos, ev_ratio) -> np.ndarray:
    """Prompt path with fixed events: prompt_k = prompt_{k-1} + inc_k, except at the (sorted)
    event calls, where prompt_k = floor(ratio * prompt_{k-1})."""
    n = len(inc)
    cum = np.cumsum(inc)
    inn = np.empty(n)
    inn[0] = P0
    i, cur = 0, float(P0)
    for s, r in zip(ev_pos, ev_ratio):
        s = int(s)
        inn[i + 1:s] = cur + cum[i + 1:s] - cum[i]
        inn[s] = np.floor(r * inn[s - 1])
        i, cur = s, float(inn[s])
    inn[i + 1:] = cur + cum[i + 1:] - cum[i]
    return inn


def _tool_slots(shares: np.ndarray, last: np.ndarray, rng) -> np.ndarray:
    """Calls whose response invokes tools. Default: the non-final calls of every turn. If the
    shares are exact fractions with a small denominator m (they come from a real session with a
    multiple of m tool calls), the number of slots is the multiple of m nearest calls - turns, so
    that the shares are realized exactly; missing slots are final calls, surplus ones are dropped."""
    C = len(last)
    inner = np.flatnonzero(~last)
    want = len(inner)
    s = np.nan_to_num(shares)
    ms = np.arange(1, C + 1)
    sm = s[None, :] * ms[:, None]
    hit = np.flatnonzero((np.abs(sm - np.rint(sm)).max(1) < 1e-7) & (np.rint(sm).sum(1) == ms))
    if len(hit):
        m = int(ms[hit[0]])
        want = int(np.clip(m * max(1, round(len(inner) / m)), m, (C // m) * m))
    want = max(1, want)
    if want <= len(inner):
        return np.sort(rng.choice(inner, want, replace=False)) if want < len(inner) else inner
    extra = rng.choice(np.flatnonzero(last), want - len(inner), replace=False)
    return np.sort(np.concatenate([inner, extra]))


def _largest_remainder(shares: np.ndarray, m: int) -> np.ndarray:
    s = np.nan_to_num(np.asarray(shares, dtype=float)).clip(min=0)
    if m <= 0 or s.sum() <= 0:
        return np.zeros(len(s), dtype=np.int64)
    q = s / s.sum() * m
    base = np.floor(q + 1e-9).astype(np.int64)
    rest = m - base.sum()
    if rest > 0:
        base[np.argsort(-(q - base), kind="stable")[:rest]] += 1
    return base


def _sticky_order(counts: np.ndarray, stick: float, rng) -> np.ndarray:
    """A sequence with exactly ``counts`` items per category; each item repeats the previous
    category with probability ``stick`` (if any is left), else it is drawn from what remains."""
    left = counts.astype(np.int64).copy()
    m = int(left.sum())
    out = np.empty(m, dtype=np.int64)
    if m == 0:
        return out
    if (left > 0).sum() == 1:
        out[:] = int(np.argmax(left))
        return out
    u = rng.random((m, 2))
    prev = -1
    tot = m
    for i in range(m):
        if prev >= 0 and left[prev] > 0 and u[i, 0] < stick:
            c = prev
        else:
            c = int(np.searchsorted(np.cumsum(left), u[i, 1] * tot, side="right"))
            c = min(c, len(left) - 1)
        out[i] = c
        left[c] -= 1
        tot -= 1
        prev = c
    return out


# ------------------------------------------------------------------------------ the model
@dataclass
class CallModel:
    design: str = "pooled"          # "pooled" | "knn"
    ar: bool = True                 # AR(1) copula on consecutive residuals (pooled design)
    k: int = 5                      # donors (knn design)
    loo: bool = False               # knn: skip donors at distance 0 (the row itself; isolation tests)
    match_duration: bool = True
    tabs: dict = field(default_factory=dict)      # name -> quantile table [strata, len(LEVELS)]
    par: dict = field(default_factory=dict)       # scalars and small arrays
    record: dict = field(default_factory=dict)    # what to_yaml writes
    store: dict = field(default_factory=dict)     # knn: per-session residuals
    train_features: pd.DataFrame | None = None

    # ----------------------------------------------------------------------- public API
    def generate(self, x_s, rng: np.random.Generator, compaction: str = "auto") -> list[Call]:
        """The session's calls. ``compaction``: "auto" = realize x_s['compactions'] (free hazard
        if it is NaN), "hazard" = ignore it and let the hazard decide."""
        a = self.generate_arrays(x_s, rng, compaction)
        names = [*CATS, None]
        return [Call(idx=i, kind=a["kind"][i], gap_before_s=float(a["gap"][i]), latency_s=float(a["latency"][i]),
                     in_tokens=int(a["in_tokens"][i]), new_tokens=int(a["new_tokens"][i]),
                     out_tokens=int(a["out_tokens"][i]), hash_ids=None,
                     tool_category=names[a["cat"][i]], spawns=[], compaction=bool(a["compaction"][i]))
                for i in range(len(a["kind"]))]

    def generate_arrays(self, x_s, rng: np.random.Generator, compaction: str = "auto") -> dict:
        P = self.par
        C = _num(x_s, "calls", 1.0)
        C = max(1, int(round(C))) if C == C else 1
        Tf = _num(x_s, "turns")
        has_turns = Tf == Tf
        T = min(max(1, int(round(Tf))), C) if has_turns else 1
        prov = _prov_idx(_num(x_s, "provider"))
        info = {}

        # ---- structure
        sizes = self._turn_sizes(T, C, rng)
        ts = np.zeros(C, bool)
        ts[np.cumsum(sizes)[:-1]] = True
        ts[0] = True
        turn_idx = np.cumsum(ts) - 1
        starts = np.flatnonzero(ts)
        step = np.arange(C) - starts[turn_idx] + 1
        last = np.ones(C, bool)
        last[:-1] = ts[1:]
        kind = np.where(ts, "user", "tool_result").astype(object) if has_turns else np.full(C, "unknown", object)
        nonfirst = np.arange(C) > 0
        intra = nonfirst & ~ts
        tstart = nonfirst & ts

        # ---- tool categories (of the tools invoked by each call's response)
        cat = np.full(C, NONE_CAT, dtype=np.int64)
        shares = np.array([_num(x_s, c) for c in phi.TOOL_SHARE])
        if not np.isnan(shares).all() and np.nansum(shares) > 0:
            slots = _tool_slots(shares, last, rng)
            cat[slots] = _sticky_order(_largest_remainder(shares, len(slots)), P["tool_stick"], rng)
        prev_cat = np.roll(cat, 1)

        donors = self._donors(x_s) if self.design == "knn" else None

        # ---- medians (drawn from the training population when x_s cannot give them)
        def med(name, need):
            v = _num(x_s, name)
            if v != v and need:
                v = float(np.exp(_draw(self.tabs["feat_" + name], np.zeros(1, int), rng.random(1))[0]) - 1.0)
                info.setdefault("imputed", []).append(name)
            return v
        new_med = med("new_tokens_med", C > 1)
        out_med = med("out_tokens_med", True)
        tw_med = med("tool_wait_med_s", intra.any())
        hp_med = med("human_pause_med_s", tstart.any())
        P0 = _num(x_s, "first_prompt")
        if P0 != P0:
            P0 = float(np.exp(_draw(self.tabs["feat_first_prompt"], np.zeros(1, int), rng.random(1))[0]) - 1.0)
        P0 = int(round(max(P0, 0.0)))

        # ---- output tokens
        r = self._resid("out", int(_bucket(out_med, OUT_MED_EDGES)) * 2 + last.astype(int), rng, donors,
                        sub=last.astype(int))
        out = _order_stat_scale((out_med + OUT_EPS) * np.exp(r) - OUT_EPS, out_med, OUT_EPS)
        out = _round_keep_median(np.maximum(out, 0.0), out_med).astype(np.int64)

        # ---- rewrites (non-compaction shrinks) and the number of compactions asked for
        n_c = _num(x_s, "compactions")
        free = compaction == "hazard" or n_c != n_c
        n_c = None if free else max(0, int(round(n_c)))
        cb = int(_bucket(C, CALLS_EDGES))
        p_shr = np.where(ts, P["p_shrink"][prov][cb][0], P["p_shrink"][prov][cb][1])
        shr_pos = np.flatnonzero(nonfirst & (rng.random(C) < p_shr))
        ns_ = len(shr_pos)
        cs = _num(x_s, "cacheable_share")
        pairs = P["shr_pairs"][prov][int(_bucket(cs, CS_EDGES)) if cs == cs else len(CS_EDGES) + 1]
        j = rng.integers(0, len(pairs), ns_)
        shr_ratio, shr_keep = np.clip(pairs[j, 0], 0.51, 0.9999), np.clip(pairs[j, 1], 0.0, 1.0)

        # ---- new tokens. Appends: median x residual. Rewrites and compactions: prompt - kept prefix,
        # which follows from the path. All of them count in the session median, so the appends are
        # scaled to the order statistic that is the median once the others are placed.
        strata_new = _new_strata(ts, turn_idx, prev_cat, step, new_med if new_med == new_med else 0.0, prov)[1:]
        sub_new = np.where(ts, -1, prev_cat)[1:]
        app_idx = np.setdiff1d(np.arange(1, C), shr_pos)

        # compactions that will bring fewer new tokens than the median (kept prefix near the whole
        # prompt) shift the order statistic too; they are counted before the path is drawn, from the
        # typical trigger, so that the increments the hazard sees are already on their final scale
        below_c = 0
        if n_c:
            u_ = rng.random((2, n_c))
            est = (1.0 - np.clip(_draw(self.tabs["comp_keep"], np.full(n_c, prov), u_[0]), 0, 1)) *                 np.clip(_draw(self.tabs["comp_ratio"], np.full(n_c, prov), u_[1]), 0, 0.49) * P["trigger_med"][prov]
            below_c = int((est < new_med).sum())

        def fit_median(inc, idx, below):
            if len(idx) and (C - 1 - len(idx)) * 2 < (C - 1):
                sc = _order_stat_scale(inc[idx], new_med, NEW_EPS, C - 1, below)
                inc[idx] = _round_keep_median(sc, new_med, C - 1, below)
            return inc

        def draw_inc() -> np.ndarray:
            inc = np.zeros(C)
            if C > 1:
                r = self._resid("new", strata_new, rng, donors, sub=sub_new)
                inc[1:] = np.maximum((new_med + NEW_EPS) * np.exp(r) - NEW_EPS, 0.0)
                inc[shr_pos] = 0.0
                below = below_c
                if ns_ and len(app_idx):   # first pass without compaction: how many rewrites fall under the median
                    inc[app_idx] = np.rint(_order_stat_scale(inc[app_idx], new_med, NEW_EPS))
                    p_ = _replay(P0, inc, shr_pos, shr_ratio)[shr_pos]
                    below += int((p_ - np.floor(shr_keep * p_) < new_med).sum())
                inc = fit_median(inc, app_idx, below)
                inc[1:] = np.rint(inc[1:])
            return inc

        # ---- context path with compaction
        inc, inn, comp_idx, comp_ratio, c_scale = self._context(P0, draw_inc, app_idx, new_med, shr_pos, shr_ratio,
                                                                prov, n_c, rng, info)
        keep_s = ~np.isin(shr_pos, comp_idx)
        ev_pos = np.concatenate([shr_pos[keep_s], comp_idx])
        ev_rat = np.concatenate([shr_ratio[keep_s], comp_ratio])
        ev_keep = np.concatenate([shr_keep[keep_s], np.clip(_draw(self.tabs["comp_keep"], np.full(len(comp_idx), prov),
                                                                  rng.random(len(comp_idx))), 0, 1)])
        o = np.argsort(ev_pos, kind="stable")
        ev_pos, ev_rat, ev_keep = ev_pos[o], ev_rat[o], ev_keep[o]
        rest = np.setdiff1d(np.arange(1, C), ev_pos)
        new = inc.copy()
        for _ in range(6):
            # the events are placed: put the median back on the appends and replay the same events
            new = inc.copy()
            new[0] = inn[0]
            new[ev_pos] = inn[ev_pos] - np.floor(ev_keep * inn[ev_pos])
            if C < 2 or not len(ev_pos) or abs(np.median(new[1:]) - new_med) <= TOLERANCE["new_tokens_med"]:
                break
            inc = fit_median(inc, rest, int((new[ev_pos] < new_med).sum()))
            inn = _replay(P0, inc, ev_pos, ev_rat)
        comp = phi.compaction_flags(inn, np.arange(C) == 0)
        if n_c is not None and int(comp.sum()) != n_c:
            info["compaction_miss"] = int(comp.sum()) - n_c

        # ---- gaps and latency
        gap = np.zeros(C)
        if intra.any():
            twb = int(_bucket(tw_med, TW_EDGES))
            r = self._resid("gap_tool", (prev_cat * (len(TW_EDGES) + 1) + twb)[intra], rng, donors, sub=prev_cat[intra])
            gap[intra] = _order_stat_scale((tw_med + GAP_EPS) * np.exp(r) - GAP_EPS, tw_med, GAP_EPS)
        if tstart.any():
            k = int(tstart.sum())
            r = self._resid("gap_human", np.full(k, int(_bucket(hp_med, HP_EDGES))), rng, donors)
            gap[tstart] = _order_stat_scale((hp_med + GAP_EPS) * np.exp(r) - GAP_EPS, hp_med, GAP_EPS)
        lat = np.exp(_draw(self.tabs["latency"], prov * (len(OUT_EDGES) + 1) + _bucket(out, OUT_EDGES),
                           rng.random(C))) - LAT_EPS
        lat = np.maximum(lat, 0.0)
        dur = _num(x_s, "duration_s")
        if self.match_duration and dur == dur:
            gap, lat, info["theta"], info["lat_scale"] = self._fit_duration(gap, lat, intra, tstart, tw_med, hp_med, dur)

        return {"kind": kind, "turn_idx": turn_idx, "gap": gap, "latency": lat, "in_tokens": inn.astype(np.int64),
                "new_tokens": np.maximum(new, 0).astype(np.int64), "out_tokens": out, "cat": cat,
                "compaction": comp, "info": info}

    # ------------------------------------------------------------------ pieces of generate
    def _turn_sizes(self, T: int, C: int, rng) -> np.ndarray:
        if T <= 1:
            return np.array([C], dtype=np.int64)
        if C == T:
            return np.ones(T, dtype=np.int64)
        b = int(_bucket(T, T_EDGES))
        p = rng.gamma(self.par["turn_alpha"][b], 1.0, T) + 1e-300
        p[0] *= self.par["turn_first_boost"][b]
        return 1 + rng.multinomial(C - T, p / p.sum())

    def _resid(self, name: str, strata: np.ndarray, rng, donors, sub=None) -> np.ndarray:
        """Log residuals for one quantity. pooled: quantile tables (AR copula); knn: donors' residuals."""
        n = len(strata)
        if n == 0:
            return np.empty(0)
        if donors is not None:
            return self._resid_knn(name, strata, rng, donors, sub)
        u = _ar_uniform(n, self.par["ar"].get(name, 0.0) if self.ar else 0.0, rng)
        return _draw(self.tabs[name], strata, u)

    def _resid_knn(self, name, strata, rng, donors, sub) -> np.ndarray:
        st = self.store[name]
        seg = [np.arange(st["off"][d], st["off"][d + 1]) for d in donors]
        idx = np.concatenate(seg) if seg else np.empty(0, np.int64)
        vals, keys = st["val"][idx], (st["sub"][idx] if st["sub"] is not None else None)
        out = np.empty(len(strata))
        todo = np.ones(len(strata), bool)
        if keys is not None and sub is not None:
            for s in np.unique(sub):
                pool = vals[keys == s]
                m = sub == s
                if len(pool) >= 3:
                    out[m] = pool[rng.integers(0, len(pool), int(m.sum()))]
                    todo[m] = False
            if name == "new":          # no donor value for this tool category: any donor value with the same trigger
                for trig in (True, False):
                    m = todo & ((sub < 0) == trig)
                    pool = vals[(keys < 0) == trig]
                    if m.any() and len(pool) >= 3:
                        out[m] = pool[rng.integers(0, len(pool), int(m.sum()))]
                        todo[m] = False
        if todo.any() and len(vals) >= 3 and name != "new":
            out[todo] = vals[rng.integers(0, len(vals), int(todo.sum()))]
            todo[:] = False
        if todo.any():                 # donors have nothing usable: pooled table
            out[todo] = _draw(self.tabs[name], strata[todo], rng.random(int(todo.sum())))
        return out

    def _donors(self, x_s) -> np.ndarray:
        K = self.store["knn"]
        z = np.empty(len(KNN_COLS))
        for i, c in enumerate(KNN_COLS):
            v = _num(x_s, c)
            z[i] = v if c in _LINEAR else np.log10(1.0 + max(v, 0.0)) if v == v else np.nan
        nan = np.isnan(z)
        zz = np.where(nan, 0.0, (z - K["mu"]) / K["sd"])
        q = np.concatenate([zz, nan[K["miss"]].astype(float)])
        d = np.sqrt(((K["Z"] - q) ** 2).sum(1))
        if self.loo:
            d = np.where(d < 1e-9, np.inf, d)
        return np.argpartition(d, min(self.k, len(d) - 1))[: self.k]

    # ---- context path -----------------------------------------------------------------
    def _threshold(self, cur: float, prov: int, ext: bool, c: float, v: float, w: float) -> float:
        """Trigger prompt size for a run that starts at ``cur``: inverse of the hazard's survival."""
        W = W_REF[prov] * c
        logS = self.par["haz_logS"][prov * 2 + int(ext)]
        b0 = min(int(cur / W / HAZ_DU), HAZ_NB - 1)
        base = logS[b0 - 1] if b0 > 0 else 0.0
        b = b0 + int(np.searchsorted(-(logS[b0:] - base), -np.log1p(-min(v, 1 - 1e-12)), side="left"))
        if b >= HAZ_NB:
            return np.inf
        return max((b + w) * HAZ_DU * W, float(COMPACT_MIN_CTX))

    def _walk(self, P0, inc, shr_pos, shr_ratio, prov, c, V, n_max=None):
        """One context path. ``c`` = None: no compaction at all. Returns (prompts, compaction call indices)."""
        n = len(inc)
        cum = np.cumsum(inc)
        inn = np.empty(n)
        inn[0] = P0
        comps, ratios = [], []
        i, cur, sp, j = 0, float(P0), 0, 0
        runmax = cur
        ext = False
        nv = len(V["v"])
        thr = np.inf if c is None else self._threshold(cur, prov, ext, c, V["v"][0], V["w"][0])
        ns_ = len(shr_pos)
        while i < n - 1:
            s = int(shr_pos[sp]) if sp < ns_ else n
            k = s
            if thr < np.inf:
                k = i + int(np.searchsorted(cum[i:s], thr - cur + cum[i], side="left"))
            if k <= s - 1 and k + 1 < n and j < nv and (n_max is None or j < n_max):
                inn[i + 1:k + 1] = cur + cum[i + 1:k + 1] - cum[i]
                pre = inn[k]
                rj = float(min(V["ratio"][j], 0.49))
                post = float(np.floor(rj * pre))
                inn[k + 1] = post
                comps.append(k + 1)
                ratios.append(rj)
                j += 1
                runmax = max(runmax, pre)
                ext = runmax > EXT_AT * W_REF[prov] * c
                i, cur = k + 1, post
                while sp < ns_ and shr_pos[sp] <= i:
                    sp += 1
                thr = self._threshold(cur, prov, ext, c, V["v"][j], V["w"][j]) if j < nv else np.inf
            else:
                inn[i + 1:s] = cur + cum[i + 1:s] - cum[i]
                if s >= n:
                    break
                prevp = inn[s - 1]
                inn[s] = np.floor(shr_ratio[sp] * prevp)
                runmax = max(runmax, prevp)
                i, cur = s, float(inn[s])
                sp += 1
        return inn, np.array(comps, dtype=np.int64), np.array(ratios)

    def _draws(self, prov, m, rng) -> dict:
        return {"v": rng.random(m + 1), "w": rng.random(m + 1),
                "ratio": np.clip(_draw(self.tabs["comp_ratio"], np.full(m + 1, prov), rng.random(m + 1)), 0.0, 0.499)}

    def _context(self, P0, draw_inc, app_idx, new_med, shr_pos, shr_ratio, prov, n_c, rng, info):
        """Increments and prompt path. ``n_c`` None: the hazard runs free. Otherwise the path is
        drawn CONDITIONALLY on n_c compactions: (1) rejection, i.e. fresh increments and fresh
        triggers until the hazard yields exactly n_c (the exact conditional law of the model);
        (2) if ``REJECT_TRIES`` fail, the tail of the closest proposal's increments is tempered
        (exponent theta nearest 1 that gives n_c); (3) if that fails too, the session's effective
        window is scaled (c nearest 1)."""
        inc = draw_inc()
        n = len(inc)
        if n_c is None:
            V = self._draws(prov, max(8, n // 2), rng)
            return (inc, *self._walk(P0, inc, shr_pos, shr_ratio, prov, 1.0, V), 1.0)
        best = None
        for attempt in range(REJECT_TRIES):
            if attempt:
                inc = draw_inc()
            V = self._draws(prov, n_c + 2, rng)
            inn, comps, ratios = self._walk(P0, inc, shr_pos, shr_ratio, prov, 1.0, V, n_max=n_c + 1)
            if len(comps) == n_c:
                info["tries"] = attempt + 1
                return inc, inn, comps, ratios, 1.0
            if best is None or abs(len(comps) - n_c) < best[0] or (best[0] == abs(len(comps) - n_c) and len(comps) < n_c):
                best = (abs(len(comps) - n_c), inc, V, len(comps))
        _, base, V, k1 = best
        info["tries"] = REJECT_TRIES
        piv = max(new_med, 0.0) if new_med == new_med else 0.0   # the final pass restores the exact median
        found = None

        def at(theta, c=1.0):
            nonlocal found
            inc = base.copy()
            inc[app_idx] = np.rint(_temper(base[app_idx], piv, NEW_EPS, theta))
            inn, comps, ratios = self._walk(P0, inc, shr_pos, shr_ratio, prov, c, V, n_max=n_c + 1)
            if len(comps) == n_c:
                key = abs(np.log(max(theta, 1e-9))) + abs(np.log(c))
                if found is None or key < found[0]:
                    found = (key, inc, inn, comps, ratios, theta, c)
            return len(comps)
        # (2) count is non-decreasing in theta
        lo, hi = (0.0, 1.0) if k1 > n_c else (1.0, THETA_UP)
        k_lo, k_hi = at(lo), at(hi)
        if k_lo <= n_c <= k_hi:
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                k = at(mid)
                if k1 > n_c:                         # largest theta with count <= n_c
                    lo, hi = (mid, hi) if k <= n_c else (lo, mid)
                else:                                # smallest theta with count >= n_c
                    lo, hi = (lo, mid) if k >= n_c else (mid, hi)
        if found is None:                            # (3) effective window
            th = lo if k1 > n_c else hi
            lo, hi = (1.0, 64.0) if at(th, 1.0) > n_c else (1 / 64, 1.0)
            for _ in range(24):
                mid = np.sqrt(lo * hi)
                lo, hi = (mid, hi) if at(th, mid) > n_c else (lo, mid)
                if found is not None:
                    break
        if found is None:
            inc = base.copy()
            inn, comps, ratios = self._walk(P0, inc, shr_pos, shr_ratio, prov, 1.0, V, n_max=n_c)
            return inc, inn, comps, ratios, 1.0
        _, inc, inn, comps, ratios, theta, c = found
        info["theta_new"], info["c_scale"] = theta, c
        return inc, inn, comps, ratios, c

    # ---- duration ---------------------------------------------------------------------
    def _fit_duration(self, gap, lat, intra, tstart, tw_med, hp_med, dur):
        """Make gaps + latencies add up to ``dur`` without moving the medians. Order: (1) the tail of
        the human pauses (exponent theta on the part above the median), (2) a latency scale within
        ``LAT_SCALE``, (3) the tail of the tool waits, (4) any latency scale. Human pauses come first
        because they carry the duration; one exponent shared with the tool waits (first version)
        doubled the share of tool waits above 5 min (0.84% vs 0.47% real on Copilot-Azure, 1.24% vs
        0.64% on TraceLab) and with it the TTL misses inside turns."""
        C = len(gap)
        if C == 1:
            return gap, np.array([max(dur, 0.0)]), 1.0, 1.0
        gt, gh = gap[intra], gap[tstart]
        L = lat.sum()
        pt, ph = _pivot(gt), _pivot(gh)
        tol = 1e-6 * max(dur, 1.0)

        def solve(vals, piv, target):
            def total(th):
                return _temper(vals, piv, GAP_EPS, th).sum()
            lo, hi = THETA_HARD
            if total(lo) >= target:
                return lo
            if total(hi) <= target:
                return hi
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if total(mid) < target else (lo, mid)
            return 0.5 * (lo + hi)
        th_h = solve(gh, ph, dur - L - gt.sum()) if len(gh) else 1.0
        Gh = _temper(gh, ph, GAP_EPS, th_h).sum() if len(gh) else 0.0
        Gt, th_t, s = gt.sum(), 1.0, 1.0
        if abs(Gh + Gt + L - dur) > tol:
            s = float(np.clip((dur - Gh - Gt) / L, *LAT_SCALE)) if L > 0 else 1.0
            if abs(Gh + Gt + s * L - dur) > tol:
                th_t = solve(gt, pt, dur - Gh - s * L) if len(gt) else 1.0
                Gt = _temper(gt, pt, GAP_EPS, th_t).sum() if len(gt) else 0.0
                if L > 0 and dur - Gh - Gt > 0:
                    s = (dur - Gh - Gt) / L
        out = gap.copy()
        out[intra] = _temper(gt, pt, GAP_EPS, th_t)
        out[tstart] = _temper(gh, ph, GAP_EPS, th_h)
        return np.maximum(out, 0.0), lat * s, float(th_h), float(s)

    # ---- record -----------------------------------------------------------------------
    def to_yaml(self, path) -> None:
        import yaml
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            yaml.safe_dump(_clean(self.record), fh, sort_keys=False, width=200)


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, (np.floating, float)):
        return None if v != v else float(round(float(v), 6))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


# ------------------------------------------------------------------------------ fitting
def _fit_tables(logres: np.ndarray, strata: np.ndarray, n_strata: int, parent: np.ndarray, names: list) -> tuple:
    """One quantile row per stratum; strata with < MIN_STRATUM values use their parent's pooled values."""
    arr = np.zeros((n_strata, len(LEVELS)))
    rec = {}
    for s in range(n_strata):
        x = logres[strata == s]
        note = None
        for lvl, par in enumerate(parent if isinstance(parent, list) else [parent]):
            if len(x) >= MIN_STRATUM:
                break
            x = logres[par[strata] == par[s]]
            note = f"n<{MIN_STRATUM}: pooled over its level-{lvl + 1} parent stratum"
        if len(x) < MIN_STRATUM:
            x, note = logres, f"n<{MIN_STRATUM}: pooled over all strata"
        arr[s], r = _table(x)
        if note:
            r["fallback"] = note
            r["n_own"] = int((strata == s).sum())
        rec[names[s]] = r
    return arr, rec


def _lag1_scores(logres, strata, pair_ok, n_strata) -> float:
    """Lag-1 correlation of within-stratum normal scores over consecutive calls (``pair_ok``)."""
    z = np.zeros(len(logres))
    for s in range(n_strata):
        m = strata == s
        if m.sum() > 1:
            z[m] = ndtri((pd.Series(logres[m]).rank().to_numpy() - 0.5) / m.sum())
    a, b = z[1:][pair_ok[1:]], z[:-1][pair_ok[1:]]
    if len(a) < 10:
        return 0.0
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.clip(np.nan_to_num(np.corrcoef(a, b)[0, 1]), 0.0, 0.95))


def _fit_turns(T, C, sizes_by_session) -> tuple:
    """Symmetric Dirichlet-multinomial concentration per turns bucket (grid ML) and first-turn boost."""
    grid = np.logspace(-1.5, 1.5, 61)
    nb = len(T_EDGES) + 1
    alpha, boost, rec = np.ones(nb), np.ones(nb), {}
    b_of = _bucket(T, T_EDGES)
    for b in range(nb):
        ids = np.flatnonzero((b_of == b) & (T >= 2) & (C > T))
        if len(ids) < 20:
            rec[f"bucket{b}"] = {"n_sessions": int(len(ids)), "note": "too few sessions: alpha=1, boost=1"}
            continue
        ll = np.zeros(len(grid))
        first_share, other_share = [], []
        for s in ids:
            x = sizes_by_session[s] - 1.0
            t, n = len(x), x.sum()
            ll += gammaln(t * grid) - gammaln(n + t * grid) + \
                (gammaln(x[:, None] + grid[None, :]) - gammaln(grid)[None, :]).sum(0)
            first_share.append(x[0] / n)
            other_share.append((n - x[0]) / n / (t - 1))
        alpha[b] = float(grid[int(np.argmax(ll))])
        boost[b] = float(np.mean(first_share) / max(np.mean(other_share), 1e-9))
        rec[f"bucket{b}"] = {"n_sessions": int(len(ids)), "alpha": round(alpha[b], 4),
                             "first_turn_boost": round(boost[b], 3)}
    return alpha, boost, rec


def fit_calls(train_df: pd.DataFrame, design: str = "pooled", ar: bool = True, k: int = 5, loo: bool = False,
              match_duration: bool = True) -> CallModel:
    """Fit the call-sequence model on a unified per-request frame with turn information (TraceLab)."""
    if design not in ("pooled", "knn"):
        raise ValueError(design)
    d = phi.prep(train_df)
    f = phi.session_features(d, prepared=d, engine="closed")
    n = len(d)
    code = d["_s"].to_numpy()
    ns = len(f)
    first = d["first"].to_numpy(bool)
    ts = d["turn_start"].to_numpy(bool)
    last = d["turn_last"].to_numpy(bool)
    step = d["step_pos"].to_numpy()
    inn = d["in_tokens"].to_numpy(float)
    prev = np.where(first, np.nan, np.roll(inn, 1))
    new = d["new_tokens"].to_numpy(float)
    pre = d["prefix"].to_numpy(float)
    out = d["out_tokens"].to_numpy(float)
    gap = d["gap"].to_numpy(float)
    lat = pd.to_numeric(d["latency_s"], errors="coerce").to_numpy(float) if "latency_s" in d else np.full(n, np.nan)
    comp = d["compaction"].to_numpy(bool)
    cats = phi.call_tool_category(d["tool_names"]) if "tool_names" in d else np.full(n, None, object)
    lut = {c: i for i, c in enumerate(CATS)}
    cat = np.array([lut.get(c, NONE_CAT) for c in cats], dtype=np.int64)
    prev_cat = np.where(first, NONE_CAT, np.roll(cat, 1))
    prov_s = np.array([_prov_idx(p) for p in f["provider"].to_numpy(float)])
    prov = prov_s[code]
    with np.errstate(invalid="ignore"):
        shr = (~first) & (inn < prev) & ~comp
    app = (~first) & ~comp & ~shr
    T = f["turns"].to_numpy(float)
    C = f["calls"].to_numpy(float)
    turn_no = (np.cumsum(ts) - 1) - (np.cumsum(ts) - 1)[np.flatnonzero(first)][code]
    M = CallModel(design=design, ar=ar, k=k, loo=loo, match_duration=match_duration)
    rec = {"model": "agentgen.sessions.calls.CallModel", "design": design, "ar_copula": bool(ar),
           "fitted_on": {"sessions": int(ns), "calls": int(n)},
           "conventions": {"ks_tol": KS_TOL, "min_stratum": MIN_STRATUM,
                           "residual": "log((x + eps) / (session median + eps))",
                           "eps": {"new_tokens": NEW_EPS, "out_tokens": OUT_EPS, "gaps_s": GAP_EPS},
                           "tables": "quantiles at 209 levels, interpolated linearly in log space",
                           "family_rule": "lognormal if its KS statistic <= ks_tol (n >= 30), else empirical"}}

    def per_call(col):
        return f[col].to_numpy(float)[code]
    cnt_nf = np.bincount(code, weights=(~first).astype(float), minlength=ns)[code]

    # ---- turn lengths
    tkey = np.cumsum(ts) - 1
    tlen = np.bincount(tkey)
    tsess = code[np.flatnonzero(ts)]
    bounds = np.flatnonzero(np.r_[True, tsess[1:] != tsess[:-1], True])
    sizes = {int(tsess[a]): tlen[a:b].astype(float) for a, b in zip(bounds[:-1], bounds[1:])}
    alpha, boost, r_turn = _fit_turns(np.nan_to_num(T, nan=1), C, sizes)
    M.par["turn_alpha"], M.par["turn_first_boost"] = alpha, boost
    rec["turn_lengths"] = {"family": "1 + Dirichlet-multinomial(calls - turns; alpha), first-turn weight x boost",
                           "buckets_by_turns": "2, 3-4, 5-9, 10-29, 30+", **r_turn}

    # ---- tool order
    has = cat != NONE_CAT
    idx = np.flatnonzero(has)
    same_sess = code[idx][1:] == code[idx][:-1]
    rep = float((cat[idx][1:] == cat[idx][:-1])[same_sess].mean()) if same_sess.any() else 0.0
    cnts = np.zeros((ns, len(CATS)))
    np.add.at(cnts, (code[idx], cat[idx]), 1)
    tot = cnts.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        exp_rep = np.nansum(np.where(tot[:, None] > 1, cnts * (cnts - 1) / tot[:, None], 0)) / max((tot - 1).clip(min=0).sum(), 1)
    stick = float(np.clip((rep - exp_rep) / max(1 - exp_rep, 1e-9), 0.0, 0.95))
    M.par["tool_stick"] = stick
    rec["tools"] = {"slots": "every non-final call of a turn invokes tools",
                    "share_of_non_final_calls_with_tools": round(float(has[~last].mean()), 4) if (~last).any() else None,
                    "share_of_final_calls_with_tools": round(float(has[last].mean()), 4),
                    "order": "sticky urn", "repeat_prob_observed": round(rep, 4),
                    "repeat_prob_if_shuffled": round(float(exp_rep), 4), "tool_stick": round(stick, 4),
                    "n_tool_calls": int(has.sum())}

    # ---- appended tokens
    n_user = len(TURN_EDGES) + 1
    n_step = len(STEP_EDGES) + 1
    n_med = len(MED_EDGES) + 1
    n_new = 3 * n_med * NEW_PER_MED
    s_new = _new_strata(ts, turn_no, prev_cat, step, np.nan_to_num(per_call("new_tokens_med")), prov)
    s_new_pooled = _new_strata(ts, turn_no, prev_cat, step, np.nan_to_num(per_call("new_tokens_med")), 2)
    med_new = per_call("new_tokens_med")
    with np.errstate(invalid="ignore", divide="ignore"):
        res_new = np.log((new + NEW_EPS) / (med_new + NEW_EPS))
    ok_new = app & (cnt_nf >= 3)
    one = [f"user/turn{t}" for t in ("1", "2-4", "5+")] + \
          [f"tool/{c}/step{p}" for c in [*CATS, "none"] for p in ("2-3", "4-5", "6-9", "10+")]
    names = [f"{pv}/median_{b}/{x}" for pv in ("anthropic", "openai", "pooled")
             for b in MED_NAMES for x in one]
    p1 = np.r_[np.zeros(n_user), 1 + np.repeat(np.arange(NONE_CAT + 1), n_step)].astype(int)   # trigger x category
    p2 = np.r_[np.zeros(n_user), np.ones((NONE_CAT + 1) * n_step)].astype(int)                 # trigger
    mb = np.repeat(np.arange(3 * n_med), NEW_PER_MED)          # provider x median level
    pv = mb // n_med
    t1, t2 = np.tile(p1, 3 * n_med), np.tile(p2, 3 * n_med)
    ml = mb % n_med                                            # thin strata pool over providers before median levels
    parent = [mb * 100 + t1, mb * 100 + t2, 10000 + ml * 100 + t2, 20000 + ml, 30000 + t2]
    M.tabs["new"], r_new = _fit_tables(np.r_[res_new[ok_new], res_new[ok_new]],
                                       np.r_[s_new[ok_new], s_new_pooled[ok_new]], n_new, parent, names)
    pair = ok_new & np.r_[False, ok_new[:-1]] & ~ts & ~first
    ar_new = _lag1_scores(np.where(ok_new, res_new, 0.0), np.where(ok_new, s_new, -1), pair, n_new)
    rec["new_tokens"] = {"what": "tokens appended per call, relative to the session median; by trigger "
                                 "(user message: turn number; tool result: tool category x position in turn) x "
                                 "level of the session median x provider (pooled = both, for an unknown provider)",
                         "n": int(ok_new.sum()), "lag1_normal_score_corr": round(ar_new, 4), "strata": r_new}

    # ---- output tokens
    med_out = per_call("out_tokens_med")
    res_out = np.log((out + OUT_EPS) / (med_out + OUT_EPS))
    cnt_all = np.bincount(code, minlength=ns)[code]
    ok_out = cnt_all >= 3
    n_om = len(OUT_MED_EDGES) + 1
    s_out = _bucket(med_out, OUT_MED_EDGES) * 2 + last.astype(int)
    M.tabs["out"], r_out = _fit_tables(res_out[ok_out], s_out[ok_out], 2 * n_om, np.tile(np.arange(2), n_om),
                                       [f"median_{b}/{x}" for b in ("<100", "100-200", "200-400", "400-1000", ">1000")
                                        for x in ("not_last_of_turn", "last_of_turn")])
    ar_out = _lag1_scores(np.where(ok_out, res_out, 0.0), np.where(ok_out, s_out, -1),
                          ok_out & np.r_[False, ok_out[:-1]] & ~first, 2 * n_om)
    rec["out_tokens"] = {"what": "output tokens per call, relative to the session median; by level of that median x last "
                                 "call of its turn or not", "n": int(ok_out.sum()),
                         "lag1_normal_score_corr": round(ar_out, 4), "strata": r_out}

    # ---- gaps
    known = d["turn_known"].to_numpy(bool)
    tw = per_call("tool_wait_med_s")
    hp = per_call("human_pause_med_s")
    intra = ~ts & ~first & known
    tstart = ts & ~first & known
    n_intra = np.bincount(code, weights=intra.astype(float), minlength=ns)[code]
    n_ts = np.bincount(code, weights=tstart.astype(float), minlength=ns)[code]
    n_tw = len(TW_EDGES) + 1
    s_gt = prev_cat * n_tw + _bucket(np.nan_to_num(tw), TW_EDGES)
    with np.errstate(invalid="ignore", divide="ignore"):
        res_gt = np.log((gap + GAP_EPS) / (tw + GAP_EPS))
        res_gh = np.log((gap + GAP_EPS) / (hp + GAP_EPS))
    ok_gt = intra & (n_intra >= 3)
    names = [f"{c}/median_wait_{b}" for c in [*CATS, "none"] for b in ("<0.05s", "0.05-0.2s", "0.2-1s", "1-5s", ">5s")]
    M.tabs["gap_tool"], r_gt = _fit_tables(res_gt[ok_gt], s_gt[ok_gt], (NONE_CAT + 1) * n_tw,
                                           np.repeat(np.arange(NONE_CAT + 1), n_tw), names)
    ar_gt = _lag1_scores(np.where(ok_gt, res_gt, 0.0), np.where(ok_gt, s_gt, -1),
                         ok_gt & np.r_[False, ok_gt[:-1]], (NONE_CAT + 1) * n_tw)
    rec["tool_wait"] = {"what": "idle gap before a call inside a turn, relative to the session median; by "
                                "category of the tool that ran x level of the session median",
                        "n": int(ok_gt.sum()), "lag1_normal_score_corr": round(ar_gt, 4), "strata": r_gt}
    ok_gh = tstart & (n_ts >= 3)
    s_gh = _bucket(np.nan_to_num(hp), HP_EDGES)
    M.tabs["gap_human"], r_gh = _fit_tables(res_gh[ok_gh], s_gh[ok_gh], len(HP_EDGES) + 1,
                                            np.zeros(len(HP_EDGES) + 1, int),
                                            ["median_pause_<60s", "median_pause_60-300s", "median_pause_>300s"])
    ar_gh = _lag1_scores(np.where(ok_gh, res_gh, 0.0), np.where(ok_gh, s_gh, -1), np.zeros(n, bool), 3)
    rec["human_pause"] = {"what": "idle gap before a turn-opening call, relative to the session median",
                          "n": int(ok_gh.sum()), "strata": r_gh}
    M.par["ar"] = {"new": ar_new, "out": ar_out, "gap_tool": ar_gt, "gap_human": 0.0}

    # ---- latency
    n_ob = len(OUT_EDGES) + 1
    ob = _bucket(out, OUT_EDGES)
    okl = ~np.isnan(lat)
    arr = np.zeros((3 * n_ob, len(LEVELS)))
    r_lat = {}
    for p in range(3):
        mp = okl & ((prov == p) if p < 2 else np.ones(n, bool))
        if mp.sum() < MIN_STRATUM:
            mp = okl
        a, r = _fit_tables(np.log(np.maximum(lat[mp], 0) + LAT_EPS), ob[mp], n_ob, np.zeros(n_ob, int),
                           [f"out_{b}" for b in ("<50", "50-150", "150-400", "400-1000", "1000-3000", ">3000")])
        arr[p * n_ob:(p + 1) * n_ob] = a
        r_lat[["anthropic", "openai", "pooled"][p]] = {**r, "share_zero": round(float((lat[mp] == 0).mean()), 4)}
    M.tabs["latency"] = arr
    rec["latency"] = {"what": "service time per call (s) by provider x output-length bucket; log(latency + 1e-3)",
                      "corr_log_latency_log_out": round(float(np.corrcoef(np.log(lat[okl] + .1), np.log1p(out[okl]))[0, 1]), 3)
                      if okl.sum() > 10 else None, "strata": r_lat}

    # ---- feature fallbacks (used only when x_s has NaN where a value is needed)
    rec["feature_fallbacks"] = {}
    for c in ("new_tokens_med", "out_tokens_med", "tool_wait_med_s", "human_pause_med_s", "first_prompt"):
        v = f[c].dropna().to_numpy(float)
        row, r = _table(np.log(v + 1.0)) if len(v) else (np.zeros(len(LEVELS)), {"n": 0})
        M.tabs["feat_" + c] = row[None, :]
        rec["feature_fallbacks"][c] = {"what": "log(1 + feature) over training sessions", **r}

    # ---- rewrites (non-compaction shrinks)
    n_cb = len(CALLS_EDGES) + 1
    p_shr = np.zeros((3, n_cb, 2))
    r_shr = {}
    nf = ~first
    cbk = _bucket(C, CALLS_EDGES)[code]
    for p in range(3):
        mp = nf & ((prov == p) if p < 2 else True)
        r_shr[["anthropic", "openai", "pooled"][p]] = {}
        for b in range(n_cb):
            for j, mm in enumerate((ts, ~ts)):
                m = mp & mm & (cbk == b)
                p_shr[p, b, j] = float(shr[m].mean()) if m.sum() >= MIN_STRATUM else \
                    (float(shr[mp & mm].mean()) if (mp & mm).any() else 0.0)
            r_shr[["anthropic", "openai", "pooled"][p]][["calls<20", "calls_20-99", "calls>=100"][b]] = {
                "p_at_turn_start": round(p_shr[p, b, 0], 5), "p_inside_turn": round(p_shr[p, b, 1], 5),
                "n_events": int((shr & mp & (cbk == b)).sum()), "n_calls": int(np.sum(mp & (cbk == b)))}
    M.par["p_shrink"] = p_shr
    def lin_tab(values, by, default):
        rows = []
        for p in range(3):
            v = values[(by == p) if p < 2 else np.ones(len(by), bool)]
            if len(v) < 20:
                v = values if len(values) else np.array([default])
            rows.append(np.quantile(v, LEVELS))
        return np.array(rows)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = inn / prev
        keepf = pre / np.maximum(inn, 1.0)
    prs = np.column_stack([ratio[shr], keepf[shr]])
    sub_rng = np.random.default_rng(0)
    csb = _bucket(np.nan_to_num(per_call("cacheable_share")), CS_EDGES)[shr]
    M.par["shr_pairs"] = []
    r_pairs = {}

    def cap(v):
        return v[sub_rng.choice(len(v), 50_000, replace=False)] if len(v) > 50_000 else v
    for p in range(3):
        mp = (prov[shr] == p) if p < 2 else np.ones(len(prs), bool)
        allp = prs[mp] if mp.sum() >= 20 else prs if len(prs) else np.array([[0.98, 0.8]])
        rows = []
        for b in range(len(CS_EDGES) + 1):
            v = prs[mp & (csb == b)]
            r_pairs[f"{['anthropic', 'openai', 'pooled'][p]}/cacheable_{['<0.8', '0.8-0.9', '0.9-0.95', '>0.95'][b]}"] = {
                "n": int(len(v)), "share_keep_under_half": round(float((v[:, 1] < 0.5).mean()), 4) if len(v) else None,
                "share_keep_all": round(float((v[:, 1] >= 1).mean()), 4) if len(v) else None,
                **({"fallback": "n<50: the provider's pairs"} if len(v) < 50 else {})}
            rows.append(cap(v if len(v) >= 50 else allp))
        rows.append(cap(allp))                      # cacheable_share unknown
        M.par["shr_pairs"].append(rows)
    tok = max(inn.sum(), 1.0)
    rec["rewrites"] = {"what": "prompt shrinks that are not compactions (drop <= 50% or context < 20K): "
                               "prompt_k = ratio * prompt_{k-1}, of which a fraction keep is a reused prefix",
                       "share_of_calls": round(float(shr.mean()), 5),
                       "share_of_all_miss_tokens": round(float((inn - pre)[shr].sum() / max((inn - np.where(first, 0, pre)).sum(), 1)), 4),
                       "miss_tokens_over_prompt_tokens": round(float((inn - pre)[shr].sum() / tok), 5),
                       "ratio_q05_50_95": [round(float(v), 4) for v in np.quantile(ratio[shr], [.05, .5, .95])] if shr.any() else None,
                       "keep_q05_50_95": [round(float(v), 4) for v in np.quantile(keepf[shr], [.05, .5, .95])] if shr.any() else None,
                       "share_keeping_the_whole_prompt": round(float((keepf[shr] >= 1).mean()), 4) if shr.any() else None,
                       "share_keeping_under_half": round(float((keepf[shr] < 0.5).mean()), 4) if shr.any() else None,
                       "corr_ratio_keep": round(float(np.corrcoef(ratio[shr], keepf[shr])[0, 1]), 4) if shr.sum() > 10 else None,
                       "new_tokens": "prompt - floor(keep x prompt); counts toward the session median",
                       "rate": "per call, by provider x calls bucket x (turn start | inside turn)",
                       "family": "empirical: (ratio, keep) pairs resampled jointly, by provider x level of the "
                                 "session's cacheable_share (up to 50,000 stored per cell)",
                       "pairs": r_pairs,
                       "by_provider": r_shr}

    # ---- compaction
    rec["compaction"] = _fit_compaction(M, d, f, inn, prev, pre, comp, first, code, prov, prov_s, ratio, keepf, lin_tab)

    # ---- knn store
    if design == "knn":
        _fit_knn(M, f, code, ns, res_new, ok_new, np.where(ts, -1, prev_cat), res_out, ok_out, last.astype(int),
                 res_gt, ok_gt, prev_cat, res_gh, ok_gh)
        rec["knn"] = {"k": k, "leave_exact_matches_out": bool(loo), "space": "z-scored log10(1+x) of " + ", ".join(KNN_COLS)
                      + " (shares and provider linear); NaN -> 0 plus a missing indicator",
                      "resampled": "new-token residuals by trigger and tool category, output residuals by last/not "
                                   "last, tool-wait residuals by tool category, human-pause residuals; a pooled table "
                                   "is used when the donors have fewer than 3 values"}
    M.record = rec
    M.train_features = f
    return M


def _fit_compaction(M, d, f, inn, prev, pre, comp, first, code, prov, prov_s, ratio, keepf, lin_tab) -> dict:
    n = len(inn)
    ns = len(f)
    run_start = first | comp
    rid = np.cumsum(run_start) - 1
    nr = rid[-1] + 1 if n else 0
    starts = np.flatnonzero(run_start)
    ends = np.r_[starts[1:], n] - 1                       # last row of each run
    r_start = inn[starts]
    r_max = np.maximum.reduceat(inn, starts) if n else np.empty(0)
    is_event = np.zeros(nr, bool)
    nxt = ends + 1
    okn = nxt < n
    is_event[okn] = comp[nxt[okn]] & ~first[nxt[okn]]
    r_exit = np.where(is_event, inn[ends], r_max)
    # extended flag at run start: the session's running max before the run
    sess_start = np.flatnonzero(first)
    cummax = np.empty(n)
    for a, b in zip(sess_start, np.r_[sess_start[1:], n]):
        cummax[a:b] = np.maximum.accumulate(inn[a:b])
    before = np.where(first[starts], 0.0, cummax[np.maximum(starts - 1, 0)])
    r_prov = prov[starts]
    logS = np.zeros((6, HAZ_NB))
    rec = {"heuristic": f"prompt < {COMPACT_DROP} x previous prompt and previous prompt >= {COMPACT_MIN_CTX} (phi)",
           "utilization": "u = prompt / W_ref", "W_ref": {"anthropic": W_REF[0], "openai": W_REF[1], "pooled": W_REF[2]},
           "extended_after": EXT_AT, "bin": HAZ_DU, "min_runs_at_risk": HAZ_MIN_RISK,
           "estimator": "life table over utilization: h(bin) = triggers in bin / runs at risk in bin; a run is "
                        "at risk from its first prompt to its trigger (or to its largest prompt if it never "
                        "compacted)",
           "share_of_sessions_compacting": round(float((f["compactions"] > 0).mean()), 4),
           "n_events": int(comp.sum()),
           "median_drop": round(float(np.median(1 - ratio[comp])), 4) if comp.any() else None, "strata": {}}
    caps_free, caps0 = np.zeros(3), np.zeros(3)
    smax = np.maximum.reduceat(inn, sess_start) if n else np.empty(0)
    for p in range(3):
        mp = (r_prov == p) if p < 2 else np.ones(nr, bool)
        W = W_REF[p]
        sp_ = (prov_s == p) if p < 2 else np.ones(ns, bool)
        caps_free[p] = float(smax[sp_].max()) if sp_.any() else 1e6
        z = sp_ & (f["compactions"].to_numpy() == 0)
        caps0[p] = float(np.quantile(smax[z], 0.999)) if z.sum() >= 20 else caps_free[p]
        for e in range(2):
            m = mp & ((before > EXT_AT * W) == bool(e))
            b0 = np.minimum((np.minimum(r_start[m], r_exit[m]) / W / HAZ_DU).astype(int), HAZ_NB - 1)
            b1 = np.minimum((r_exit[m] / W / HAZ_DU).astype(int), HAZ_NB - 1)
            risk = np.zeros(HAZ_NB + 1)
            np.add.at(risk, b0, 1)
            np.add.at(risk, b1 + 1, -1)
            risk = np.cumsum(risk)[:HAZ_NB]
            ev = np.bincount(b1[is_event[m]], minlength=HAZ_NB).astype(float)
            h = np.where(risk >= HAZ_MIN_RISK, ev / np.maximum(risk, 1), 0.0)
            cap_bin = min(int(caps_free[p] / W / HAZ_DU), HAZ_NB - 1)
            h[cap_bin:] = 1.0                                   # forced at the largest prompt ever observed
            h = np.clip(h, 0.0, 1.0)
            with np.errstate(divide="ignore"):
                logS[p * 2 + e] = np.cumsum(np.log1p(-np.minimum(h, 1 - 1e-12)))
            u_ev = r_exit[m][is_event[m]] / W
            name = ["anthropic", "openai", "pooled"][p] + ("/extended" if e else "/standard")
            nz = np.flatnonzero((h > 0) & (np.arange(HAZ_NB) < cap_bin))
            band = {f"{lo:.2f}-{hi:.2f}": round(float(((u_ev >= lo) & (u_ev < hi)).mean()), 4) if len(u_ev) else None
                    for lo, hi in ((0, .4), (.4, .58), (.58, .74), (.74, .9), (.9, 1.1), (1.1, 9))}
            rec["strata"][name] = {
                "n_runs": int(m.sum()), "n_events": int(is_event[m].sum()),
                "events_dropped_thin_bins": int(ev[risk < HAZ_MIN_RISK].sum()),
                "trigger_u_q10_50_90": [round(float(v), 3) for v in np.quantile(u_ev, [.1, .5, .9])] if len(u_ev) else None,
                "share_of_triggers_by_u_band": band, "forced_at_u": round(cap_bin * HAZ_DU, 2),
                "hazard": {f"{b * HAZ_DU:.2f}": [round(float(h[b]), 5), int(ev[b]), int(risk[b])] for b in nz},
                "hazard_columns": "u bin start: [hazard, triggers, runs at risk]"}
    M.par["haz_logS"] = logS
    M.par["trigger_med"] = np.array([float(np.median(prev[comp & ((prov == p) if p < 2 else True)]))
                                     if (comp & ((prov == p) if p < 2 else True)).sum() >= 5 else 0.83 * W_REF[p]
                                     for p in range(3)])
    M.par["cap_free"], M.par["cap_nocomp"] = caps_free, caps0
    rec["cap_tokens"] = {"forced_compaction_at": caps_free.tolist(), "max_prompt_of_sessions_without_compaction_q999": caps0.tolist(),
                         "order": "anthropic, openai, pooled"}
    M.tabs["comp_ratio"] = lin_tab(ratio[comp], prov[comp], 0.15)
    M.tabs["comp_keep"] = lin_tab(keepf[comp], prov[comp], 0.75)
    post = {}
    for p in range(3):
        v = ratio[comp & ((prov == p) if p < 2 else True)]
        if len(v) < 20:
            continue
        x = np.clip(v / COMPACT_DROP, 1e-6, 1 - 1e-6)
        mu, var = x.mean(), x.var()
        k_ = mu * (1 - mu) / max(var, 1e-12) - 1
        a, b = max(mu * k_, 1e-3), max((1 - mu) * k_, 1e-3)
        ks = float(kstest(x, _beta(a, b).cdf).statistic)
        post[["anthropic", "openai", "pooled"][p]] = {
            "n": int(len(v)), "ratio_q05_25_50_75_95": [round(float(q), 4) for q in np.quantile(v, [.05, .25, .5, .75, .95])],
            "beta_on_ratio_over_0.5": {"a": round(float(a), 3), "b": round(float(b), 3), "ks": round(ks, 4)},
            "family": "beta" if ks <= KS_TOL else "empirical (beta KS too high)",
            "keep_q05_50_95": [round(float(q), 4) for q in np.quantile(keepf[comp & ((prov == p) if p < 2 else True)], [.05, .5, .95])]}
        if ks <= KS_TOL:
            M.tabs["comp_ratio"][p] = COMPACT_DROP * _beta(a, b).ppf(np.clip(LEVELS, 1e-4, 1 - 1e-4))
    with np.errstate(invalid="ignore", divide="ignore"):
        cc = float(np.corrcoef(np.log(inn[comp] + 1), np.log(prev[comp]))[0, 1]) if comp.sum() > 10 else None
        ck = float(np.corrcoef(ratio[comp], keepf[comp])[0, 1]) if comp.sum() > 10 else None
    rec["post_compaction"] = {"what": "prompt after = ratio x prompt before; keep = share of the new prompt that is a "
                                      "reused prefix (ratio and keep drawn independently)",
                              "corr_log_post_log_pre": cc, "corr_ratio_keep": ck, "by_provider": post}
    return rec


def _fit_knn(M, f, code, ns, res_new, ok_new, sub_new, res_out, ok_out, sub_out, res_gt, ok_gt, sub_gt, res_gh, ok_gh):
    def pack(res, ok, sub):
        c = code[ok]
        return {"val": res[ok], "sub": None if sub is None else sub[ok], "off": np.searchsorted(c, np.arange(ns + 1))}
    M.store["new"] = pack(res_new, ok_new, sub_new)
    M.store["out"] = pack(res_out, ok_out, sub_out)
    M.store["gap_tool"] = pack(res_gt, ok_gt, sub_gt)
    M.store["gap_human"] = pack(res_gh, ok_gh, None)
    A = np.column_stack([f[c].to_numpy(float) if c in _LINEAR else np.log10(1.0 + f[c].to_numpy(float).clip(min=0))
                         for c in KNN_COLS])
    mu = np.nanmean(A, 0)
    sd = np.nanstd(A, 0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    sd = np.where((sd > 0) & ~np.isnan(sd), sd, 1.0)
    miss = np.isnan(A).any(0)
    Z = np.column_stack([np.where(np.isnan(A), 0.0, (A - mu) / sd), np.isnan(A)[:, miss].astype(float)])
    M.store["knn"] = {"Z": Z, "mu": mu, "sd": sd, "miss": miss}
