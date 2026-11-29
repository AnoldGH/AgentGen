"""Session generator: sampled feature vectors -> call sequences -> side calls -> fan-out -> prefix fill.

    model = fit(train_df)                              # skeleton only (sampler + calls)
    sessions = generate_sessions(model, n, seed=0)     # n root sessions, no hash ids

    model = fit(weka_train_df, pool_df=weka_train_df)  # complete generator, "native" profile
    model = fit(tracelab_df, pool_df=weka_df)          # complete generator, "transfer" profile
    sessions = generate_sessions(model, n, seed=0)     # n trees: every root followed by its children

Stages (findings and the evidence for each decision: experiments/sessions/INTEGRATION_NOTES.md)
  1. ``sampler``  smoothed bootstrap of the per-session feature vector x_s        (W2)
  2. ``calls``    call sequence realising x_s: the MAIN chain of the session       (W3)
  3. side calls   small helper prompts next to the main chain (titles, summaries, parallel helper
                  requests), transplanted from a real session of the structure trace
                  (``SideModel``, this module)
  4. ``fanout``   subagent spawns; every child gets its own main chain and side calls from a model
                  fitted on the structure trace's children (``ChildModel``, this module)    (W4)
  5. ``fill``     prefix hash ids for the whole tree, one id namespace per root   (W5)
  ``target``      steering changes which training rows are drawn in stage 1       (W6)

Profiles
  ``native``    the skeleton trace is the structure trace (Weka: it has parent links and hash
                ids). Side calls are taken OUT of the training frame before stages 1-2 are fitted
                (``split_side``): a side call next to a 250K-token chain looks like a compaction
                followed by a 250K-token append, which the call model cannot represent. Stages 1-2
                are fitted on root sessions only, stage 4's call model on child sessions only.
                The trace has no turn labels, and without them the call model emits no gaps (the
                whole duration goes into latency): gaps above ``BURST_GAP_S`` open a pseudo-turn
                before fitting (``with_bursts``). Call sequences that outgrow the trace's largest
                prompt are redrawn (``max_prompt``). The sampler uses ``NATIVE_SAMPLER`` (a
                narrower neighbourhood than the TraceLab-tuned default). Defaults: side calls,
                fan-out and fill all on.
  ``transfer``  the skeleton trace has no parent links or hash ids (TraceLab); the structure
                stages are fitted on ``pool_df`` (Weka). Defaults: fill on; side calls and fan-out
                OFF, because they are properties of the structure trace's population, not of the
                skeleton's (INTEGRATION_NOTES.md). ``fanout=True`` applies the Weka fan-out model
                anyway; that is assumption A1 of FANOUT_NOTES.md (fan-out depends on the parent
                only through its number of calls), untestable, and recorded in
                ``provenance["fanout"]["assumption"]``.

Timing. Sessions carry relative timing only. ``gap_before_s`` is end-of-previous-call to start, in
list order; it is NEGATIVE for a call that starts while the previous one is still running (side
calls, as in the Weka release: 6.5% of its gaps). ``types.to_unified`` and ``fill.session_clock``
rebuild the same start times from it. A child's ``start_offset_s`` is on its root's clock.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import phi
from . import target as _target
from .calls import CallModel, fit_calls
from .sampler import Sampler, fit_sampler
from .types import Call, Session

CHILD_SPEC = ("calls", "duration_s", "first_prompt", "in_tokens_med", "out_tokens_med")   # what fanout.sample gives
CHILD_K = 5              # a child's remaining features come from one of the CHILD_K nearest training children
SIDE_WINDOW = 3          # a side-call group that the main chain waited for may move this many main calls to find room
SIDE_SLACK_S = 0.5       # ... "waited" = the next main call started no earlier than this before the side call ended
SIDE_K = 5               # side-call donors: one of the SIDE_K sessions nearest in main-call count
BURST_GAP_S = 60.0       # native profile: a gap above this opens a new burst (pseudo-turn) of the skeleton
FILL_WIDE = 25           # fill="matched": partners are looked for among the FILL_WIDE nearest pool sessions
SPAWN_WINDOW = 0.1       # fanout_gaps: a joined spawn may move this share of the root's calls (at least 5 calls)
NATIVE_SAMPLER = {"k": 10, "h": 1.0}   # sampler settings of the native profile (the defaults were tuned on 6,127
#                                        TraceLab sessions; on 275 Weka roots they put the sampled rows 1.23x as far from
#                                        the training rows as held-out rows are, and stretch the duration q90 by 1.8)
PROMPT_TRIES = 8         # native profile: redraws of a call sequence whose largest prompt exceeds the trace's largest
FANOUT_TRIES = 8         # fanout_cond="count": draws of the fan-out model among which the nearest count is kept


# ------------------------------------------------------------------------------ side calls
def split_side(df: pd.DataFrame) -> tuple:
    """(main, full, side): ``full`` = df sorted by (session_id, req_idx) with a fresh index,
    ``side`` = boolean array marking its side calls (``fill.call_types``: prompt under 8K tokens
    and under a quarter of the session's largest), ``main`` = the other rows with ``req_idx``
    renumbered and ``gap_before_s`` recomputed as previous main call's end -> start."""
    from . import fill as _fill
    d = df.sort_values(["session_id", "req_idx"], kind="stable").reset_index(drop=True)
    nb = _fill.n_blocks(pd.to_numeric(d["in_tokens"], errors="coerce").fillna(0).to_numpy())
    side = np.zeros(len(d), bool)
    for idx in d.groupby("session_id", sort=False).indices.values():
        side[idx] = _fill.call_types(nb[idx]) == _fill.SIDE
    main = d[~side].copy()
    key = main["session_id"]
    main["req_idx"] = main.groupby(key, sort=False).cumcount().to_numpy()
    t = pd.to_numeric(main["t_rel"], errors="coerce").astype(float)
    lat = pd.to_numeric(main["latency_s"], errors="coerce").astype(float).fillna(0.0).clip(lower=0) \
        if "latency_s" in main else pd.Series(0.0, index=main.index)
    main["gap_before_s"] = (t - (t + lat).groupby(key, sort=False).shift(1)).astype(float)
    return main.reset_index(drop=True), d, side


def with_bursts(main: pd.DataFrame, gap_s: float | None) -> pd.DataFrame:
    """Give a frame without turn labels the turn structure the call model needs for its gaps:
    ``turn_idx`` increases wherever ``gap_before_s`` exceeds ``gap_s`` (``inf``: one turn per
    session, every gap is one population; ``None``: the frame is returned unchanged). These
    bursts are NOT user turns (no threshold separates tool waits from human pauses, see
    INTEGRATION_NOTES.md); they only split the gaps into a short and a long regime."""
    if gap_s is None:
        return main
    d = main.copy()
    g = pd.to_numeric(d["gap_before_s"], errors="coerce").astype(float).fillna(0.0)
    d["turn_idx"] = (g > gap_s).astype(float).groupby(d["session_id"], sort=False).cumsum().to_numpy()
    return d


@dataclass
class SideModel:
    """Side-call patterns of real sessions, one entry per session: ``n_main``, and per side call
    ``after`` (number of main calls started before it; 0 = before the first main call), ``dt``
    (its start minus the start of that main call; for ``after == 0`` the lead: first main start
    minus its start), ``dn`` (start of the next main call minus its start; inf after the last
    one), ``in_tokens``, ``out_tokens``, ``latency_s``. ``overlay`` transplants one
    entry onto a generated main chain."""
    entries: dict                      # session id -> entry dict
    roots: list                        # ids by kind, sorted by n_main
    children: list
    k: int = SIDE_K

    def __post_init__(self):
        self._n = {False: np.array([self.entries[i]["n_main"] for i in self.roots], float),
                   True: np.array([self.entries[i]["n_main"] for i in self.children], float)}

    def donor(self, n_main: int, is_child: bool, rng, prefer=None):
        """``prefer`` if it is a known session of that kind, else one of the k nearest in log n_main."""
        ids = self.children if is_child else self.roots
        if prefer is not None and prefer in self.entries and self.entries[prefer]["is_child"] == is_child:
            return prefer
        if not ids:
            return None
        d = np.abs(np.log(self._n[is_child]) - np.log(max(n_main, 1)))
        kk = min(self.k, len(ids))
        near = np.argpartition(d, kk - 1)[:kk]
        return ids[int(near[rng.integers(kk)])]

    def overlay(self, calls: list, rng, is_child: bool = False, prefer=None) -> tuple:
        """(calls with side calls merged in by start time, info). Main calls keep their start
        times relative to the first main call. A donor with J main calls serving K: the leading
        side calls are kept as they are; the side calls issued after the same main call stay
        together as a group, which is copied K / J times on average (stochastic rounding) at the
        same relative position, each call at its own distance from the start of the nearer of
        the two main calls around it. When the donor's main chain waited for the group (its next
        main call started after the group had ended: parallel helper requests whose results the
        next call uses), the group is moved, within ``SIDE_WINDOW`` main calls, to an interval
        long enough to hold it, so that the generated main chain is seen to wait as well; two
        groups do not share an interval while a free one is within the window."""
        K = len(calls)
        did = self.donor(K, is_child, rng, prefer) if K else None
        info = {"donor": did, "n": 0}
        if did is None:
            return calls, info
        e = self.entries[did]
        if not len(e["after"]):
            return calls, info
        lat = np.array([c.latency_s if c.latency_s is not None and c.latency_s > 0 else 0.0 for c in calls])
        gap = np.array([c.gap_before_s for c in calls], float)
        gap[0] = 0.0
        S = np.zeros(K)
        if K > 1:
            S[1:] = np.cumsum(lat[:-1] + gap[1:])
        J = e["n_main"]
        lead = e["after"] == 0
        items = [(-float(e["dt"][i]), i) for i in np.flatnonzero(lead)]        # (start rel. to first main, donor idx)
        r = K / J
        hold = np.where(e["dn"] >= e["latency_s"] - SIDE_SLACK_S, e["dt"] + e["latency_s"], 0.0)   # the main chain waited
        room = np.append(np.diff(S), np.inf)
        used = set()
        for a in np.unique(e["after"][~lead]):
            grp = np.flatnonzero(e["after"] == a)
            need = float(hold[grp].max())
            for _ in range(int(r) + (rng.random() < r - int(r))):
                j = min(max(int(((a - 1) + rng.random()) / J * K), 0), K - 1)
                if j in used or (need > 0 and room[j] < need):   # a free nearby interval that can hold the group
                    near = sorted(range(max(j - SIDE_WINDOW, 0), min(j + SIDE_WINDOW, K - 1) + 1), key=lambda q: abs(q - j))
                    free = [q for q in near if q not in used]
                    fit = [q for q in free if room[q] >= need]
                    j = fit[0] if fit else max(free, key=lambda q: room[q]) if free else j
                used.add(j)
                for i in grp:
                    if j + 1 < K and e["dn"][i] < e["dt"][i]:    # nearer to the next main call: keep that distance
                        items.append((max(S[j + 1] - float(e["dn"][i]), S[j]), i))
                    else:
                        items.append((S[j] + max(float(e["dt"][i]), 0.0), i))
        if not items:
            return calls, info
        ev = [(S[k], 0, k, None) for k in range(K)] + [(t, 1, n, i) for n, (t, i) in enumerate(items)]
        ev.sort(key=lambda x: (x[0], x[1], x[2]))
        out, prev_end = [], None
        for t, is_side, k, i in ev:
            if is_side:
                c = Call(idx=0, kind="unknown", gap_before_s=0.0, latency_s=float(e["latency_s"][i]),
                         in_tokens=int(e["in_tokens"][i]), new_tokens=int(e["in_tokens"][i]),
                         out_tokens=int(e["out_tokens"][i]), hash_ids=None, tool_category=None)
            else:
                c = calls[k]
            c.idx = len(out)
            c.gap_before_s = 0.0 if prev_end is None else float(t - prev_end)
            prev_end = t + (c.latency_s if c.latency_s is not None and c.latency_s > 0 else 0.0)
            out.append(c)
        info["n"] = len(items)
        return out, info


def fit_side(full: pd.DataFrame, side: np.ndarray, k: int = SIDE_K) -> SideModel:
    """Side-call patterns from the sorted frame and mask of ``split_side``."""
    t = pd.to_numeric(full["t_rel"], errors="coerce").to_numpy(dtype=float)
    inn = pd.to_numeric(full["in_tokens"], errors="coerce").to_numpy(dtype=float)
    out = pd.to_numeric(full["out_tokens"], errors="coerce").to_numpy(dtype=float)
    lat = pd.to_numeric(full["latency_s"], errors="coerce").astype(float).fillna(0.0).clip(lower=0).to_numpy(dtype=float) \
        if "latency_s" in full else np.zeros(len(full))
    par = full["parent_session_id"].notna().to_numpy() if "parent_session_id" in full else np.zeros(len(full), bool)
    entries = {}
    for sid, idx in full.groupby("session_id", sort=False).indices.items():
        s = side[idx]
        tm = t[idx][~s]
        after = np.cumsum(~s)[s]
        ts = t[idx][s]
        dt = np.where(after > 0, ts - tm[np.maximum(after - 1, 0)], tm[0] - ts) if len(ts) else np.zeros(0)
        dn = np.where(after < len(tm), tm[np.minimum(after, len(tm) - 1)] - ts, np.inf) if len(ts) else np.zeros(0)
        entries[sid] = {"n_main": int((~s).sum()), "is_child": bool(par[idx[0]]), "after": after.astype(np.int64),
                        "dt": dt, "dn": dn, "in_tokens": inn[idx][s], "out_tokens": out[idx][s], "latency_s": lat[idx][s]}
    order = sorted(entries, key=lambda i: (entries[i]["n_main"], str(i)))
    return SideModel(entries, [i for i in order if not entries[i]["is_child"]],
                     [i for i in order if entries[i]["is_child"]], k)


# -------------------------------------------------------------------------------- children
@dataclass
class ChildModel:
    """Call sequences of subagent sessions. ``fanout.sample`` gives a child's targets (calls,
    duration, first prompt, median prompt, median output; correlated within a root). The other
    features of x_s (median new tokens, compactions, cacheable share) are taken from one of the
    ``k`` training children nearest to those targets (z-scored log10(1 + x)); ``calls`` (fitted
    on the main chains of the training children) realises the result."""
    calls: CallModel
    feats: pd.DataFrame        # per training child: session_id, main-chain x_s, n_all (calls incl. side calls)
    Z: np.ndarray              # standardized log targets of the training children, columns CHILD_SPEC
    mu: np.ndarray
    sd: np.ndarray
    k: int = CHILD_K

    def features(self, spec: dict, rng) -> tuple:
        """(x_s of the child's main chain, donor session id, the donor's own x_s)."""
        z = (np.log10(1.0 + np.array([max(float(spec[c]), 0.0) for c in CHILD_SPEC])) - self.mu) / self.sd
        d = ((self.Z - z) ** 2).sum(1)
        kk = min(self.k, len(d))
        near = np.argpartition(d, kk - 1)[:kk]
        row = self.feats.iloc[int(near[rng.integers(kk)])]
        x = {c: float(row[c]) for c in phi.FEATURES}
        n_all = max(1, int(round(float(spec["calls"]))))
        x["calls"] = float(max(1, int(round(n_all * row["calls"] / max(row["n_all"], 1.0)))))
        x["duration_s"] = float(spec["duration_s"])
        x["first_prompt"] = float(max(int(round(float(spec["first_prompt"]))), 1))
        if row["out_tokens_med"] == row["out_tokens_med"]:
            x["out_tokens_med"] = float(spec["out_tokens_med"])
        if x["compactions"] == x["compactions"]:
            x["compactions"] = float(min(x["compactions"], max((x["calls"] - 1) // 2, 0)))
        x["children"], x["max_live_children"] = 0.0, 0.0
        own = {c: float(row[c]) for c in phi.FEATURES}
        return x, row["session_id"], own


def fit_child(main: pd.DataFrame, full: pd.DataFrame, calls_kw: dict | None = None, k: int = CHILD_K) -> ChildModel | None:
    """Child model from the main-chain frame and the full frame of the structure trace."""
    ch = main[main["parent_session_id"].notna()]
    if ch["session_id"].nunique() < 10:
        return None
    f = phi.session_features(ch, extra=True, engine="closed").reset_index(drop=True)
    fc = full[full["parent_session_id"].notna()]
    key = fc["session_id"]
    g = fc.groupby(key, sort=False)
    t = pd.to_numeric(fc["t_rel"], errors="coerce").astype(float)
    lat = pd.to_numeric(fc["latency_s"], errors="coerce").astype(float).fillna(0.0).clip(lower=0)
    a = pd.DataFrame({"calls": g.size().astype(float), "duration_s": (t + lat).groupby(key).max() - t.groupby(key).min(),
                      "first_prompt": g["in_tokens"].first().astype(float),
                      "in_tokens_med": g["in_tokens"].median().astype(float),
                      "out_tokens_med": g["out_tokens"].median().astype(float)}).reindex(f["session_id"])
    f["n_all"] = a["calls"].to_numpy()
    L = np.log10(1.0 + a[list(CHILD_SPEC)].to_numpy(dtype=float).clip(min=0))
    mu, sd = L.mean(0), np.where(L.std(0) > 0, L.std(0), 1.0)
    return ChildModel(fit_calls(ch, **dict(calls_kw or {})), f, (L - mu) / sd, mu, sd, k)


# ----------------------------------------------------------------------------------- model
@dataclass
class Model:
    sampler: Sampler
    calls: CallModel
    meta: dict = field(default_factory=dict)
    features: pd.DataFrame | None = None   # training x_s rows in sampler order: what targets and buckets are solved on
    # stages of the complete generator (None: not fitted); see ``fit(pool_df=...)``
    pool: object | None = None             # fill.Pool
    fanout: object | None = None           # fanout.FanoutModel
    child: ChildModel | None = None
    side: SideModel | None = None

    @property
    def profile(self) -> str:
        return self.meta.get("profile", "skeleton")


def _has_parents(df: pd.DataFrame) -> bool:
    return "parent_session_id" in df and bool(df["parent_session_id"].notna().any())


def fit(train_df: pd.DataFrame, sampler_kw: dict | None = None, calls_kw: dict | None = None,
        pool_df: pd.DataFrame | None = None, profile: str = "auto", fanout_kw: dict | None = None,
        stages=("pool", "fanout", "side"), burst_gap_s: float | None = BURST_GAP_S) -> Model:
    """Fit the generator on a unified per-request frame (see CONTRACT.md).

    ``pool_df=None``: sampler + calls on ``train_df`` as it is (the skeleton generator).
    ``pool_df``: the structure trace (Weka: parent links and real hash ids); the stages named in
    ``stages`` are fitted on it: the fill pool, the fan-out model with the child model, the
    side-call patterns. ``profile``: "native" (``train_df`` is itself a structure trace: its side
    calls are split off and the skeleton is fitted on the main chains of its ROOT sessions),
    "transfer" (the skeleton is fitted on ``train_df`` unchanged), "auto" = native iff
    ``train_df`` has parent links. Pass the same training frame as both arguments to keep an
    evaluation split clean: nothing else is read. ``burst_gap_s``: a structure trace without
    turn labels gets pseudo-turns from its gaps before the call models are fitted
    (``with_bursts``); generated calls keep kind "unknown", as in that trace.
    """
    sampler_kw = dict(sampler_kw or {})
    calls_kw = dict(calls_kw or {})
    if pool_df is None:
        feats = phi.session_features(train_df, extra=True, engine="closed")
        return Model(sampler=fit_sampler(feats, **sampler_kw), calls=fit_calls(train_df, **calls_kw),
                     meta={"n_train_sessions": int(len(feats)), "sampler_kw": sampler_kw, "calls_kw": calls_kw},
                     features=feats.reset_index(drop=True))
    if profile == "auto":
        profile = "native" if _has_parents(train_df) else "transfer"
    if profile not in ("native", "transfer"):
        raise ValueError(profile)
    from . import fanout as _fanout
    from . import fill as _fill
    p_main, p_full, p_side = split_side(pool_df)
    bursts = burst_gap_s if not pd.to_numeric(p_main["turn_idx"], errors="coerce").notna().any() else None
    p_main = with_bursts(p_main, bursts)
    if profile == "native":
        sampler_kw = {**NATIVE_SAMPLER, **sampler_kw}
        main = p_main if pool_df is train_df else with_bursts(split_side(train_df)[0], bursts)
        feats = phi.session_features(main, extra=True, engine="closed")      # children are counted before roots are selected
        feats = feats[feats["parent_session_id"].isna()].reset_index(drop=True)
        skel = main[main["parent_session_id"].isna()]
    else:
        skel = train_df
        feats = phi.session_features(train_df, extra=True, engine="closed").reset_index(drop=True)
    m = Model(sampler=fit_sampler(feats, **sampler_kw), calls=fit_calls(skel, **calls_kw),
              meta={"n_train_sessions": int(len(feats)), "sampler_kw": sampler_kw, "calls_kw": calls_kw,
                    "profile": profile, "burst_gap_s": bursts,
                    "max_prompt": float(pd.to_numeric(skel["in_tokens"], errors="coerce").max()),
                    "max_prompt_child": float(pd.to_numeric(p_main.loc[p_main["parent_session_id"].notna(), "in_tokens"],
                                                            errors="coerce").max()) if _has_parents(p_main) else None,
                    "pool_sessions": int(p_full["session_id"].nunique()),
                    "pool_side_calls": int(p_side.sum())},
              features=feats)
    if "pool" in stages and phi._has_hashes(pool_df):
        m.pool = _fill.build_pool(pool_df)
    if "fanout" in stages and _has_parents(pool_df):
        m.fanout = _fanout.fit_fanout(pool_df, **dict(fanout_kw or {}))
        m.child = fit_child(p_main, p_full, calls_kw)
    if "side" in stages:
        m.side = fit_side(p_full, p_side)
    return m


def pilot(model: Model, level: str = "rows", k: int | None = None, seed: int = 987654321, h: float | None = None,
          compaction: str = "auto") -> pd.DataFrame:
    """Realised rows per donor for calibrated targets (``target.solve_weights(pilot=...)``).

    ``level="rows"``: ``k`` (default 8) unweighted smoothed-bootstrap draws per training row on
    average. ``level="sessions"``: ``k`` (default 2) generated sessions per training row on
    average, features recomputed from their calls by ``phi.session_features``. Both carry
    ``donor``. Cached on the model (``meta["pilot"]``); the seed differs from generation seeds.
    The pilot sessions are skeletons (no side calls, fan-out or fill): targets are statements
    about x_s, which describes the main chain.
    """
    if level not in ("rows", "sessions"):
        raise ValueError(level)
    k = (8 if level == "rows" else 2) if k is None else int(k)
    key = (level, k, seed, h, compaction if level == "sessions" else None)
    cache = model.meta.setdefault("pilot", {})
    if key not in cache:
        m = k * model.sampler.n
        if level == "rows":
            cache[key] = model.sampler.sample(m, np.random.default_rng(seed), h=h).drop(columns="provenance")
        else:
            from .types import to_unified
            pos = {r: i for i, r in enumerate(model.sampler.ids)}
            parts = []
            for j, a in enumerate(range(0, m, 2000)):          # in batches: Session objects are heavy
                ss = generate_sessions(model, min(2000, m - a), seed=seed + j, h=h, compaction=compaction, tag="pilot",
                                       fanout=False, fill=False, side=False)
                g = phi.session_features(to_unified(ss, validate=False), extra=True, engine="closed")
                donor = {s_.id: pos[s_.provenance["row"]] for s_ in ss}
                g["donor"] = g["session_id"].map(donor).to_numpy()
                parts.append(g.drop(columns=[c for c in ("client_id", "parent_session_id") if c in g]))
            cache[key] = pd.concat(parts, ignore_index=True)
    return cache[key]


# ------------------------------------------------------------------------------ tree stages
def _clock(calls: list) -> tuple:
    """(start, end) of every call on the session's closed-loop clock (``types.to_unified``)."""
    n = len(calls)
    lat = np.array([c.latency_s if c.latency_s is not None and c.latency_s > 0 else 0.0 for c in calls], float)
    gap = np.array([c.gap_before_s for c in calls], float)
    s = np.zeros(n)
    if n > 1:
        s[1:] = np.cumsum(lat[:-1] + gap[1:])
    return s, s + lat


def _draw_calls(cm, xs: dict, rng, compaction: str, cap, donor: dict | None = None) -> tuple:
    """(calls, x_s realised, redraws). ``cap``: largest prompt of the training trace. A sequence
    that exceeds it is redrawn for the same x_s, at most ``PROMPT_TRIES`` times; if every draw
    exceeds it, x_s is infeasible (a perturbed row asking for more growth than its compactions
    can undo: such a draw can reach tens of millions of tokens) and the DONOR's own feature row
    is realised instead, again at most ``PROMPT_TRIES`` times; the draw with the smallest
    largest prompt is kept if none fits."""
    calls = cm.generate(xs, rng, compaction=compaction)
    if cap is None or not calls:
        return calls, xs, 0

    def top(cc):
        return max(c.in_tokens for c in cc)
    best, n = (top(calls), calls, xs), 0
    for x in (xs, donor):
        if x is None:
            continue
        while best[0] > cap and n < PROMPT_TRIES * (1 if x is xs else 2):
            calls = cm.generate(x, rng, compaction=compaction)
            n += 1
            if top(calls) < best[0]:
                best = (top(calls), calls, x)
    return best[1], best[2], n


def _unlabel(calls: list) -> None:
    """Bursts are not user turns: calls of a trace without turn labels keep kind "unknown"."""
    for c in calls:
        c.kind = "unknown"


def _main_idx(calls: list) -> list:
    from . import fill as _fill
    typ = _fill.call_types(_fill.n_blocks([c.in_tokens for c in calls]))
    return [i for i in range(len(calls)) if typ[i] != _fill.SIDE]


def _exact_count(fm, specs: list, want: int, pf: dict, calls: list, rng, cand, tries: int = 50) -> list:
    """Bring a fan-out draw to exactly ``want`` children: events of further draws are added (on
    calls that do not spawn yet) while it is short, then whole events are dropped at random while
    that does not undershoot, then the last children of the largest event."""
    used = {s["spawn_call"] for s in specs}
    for _ in range(tries):
        if len(specs) >= want or len(used) >= len(cand):
            break
        ev0 = 1 + max(s["event"] for s in specs)
        for s in fm.sample(pf, calls, rng, force_spawn=True, candidates=[c for c in cand if c not in used]):
            specs.append({**s, "event": ev0 + s["event"]})
        used = {s["spawn_call"] for s in specs}
    while len(specs) > want:
        size = {}
        for s in specs:
            size[s["event"]] = size.get(s["event"], 0) + 1
        drop = [e for e, m in size.items() if len(specs) - m >= want]
        if drop and len(size) > 1:
            e = drop[int(rng.integers(len(drop)))]
            specs = [s for s in specs if s["event"] != e]
        else:
            e = max(size, key=size.get)
            last = max(s["rank"] for s in specs if s["event"] == e)
            specs = [s for s in specs if not (s["event"] == e and s["rank"] == last)]
    size = {}
    for s in specs:
        size[s["event"]] = size.get(s["event"], 0) + 1
    specs = [{**s, "batch_size": size[s["event"]]} for s in specs]
    return sorted(specs, key=lambda s: (s["spawn_call"], s["rank"]))


def _fit_gaps(placed: list, calls: list, cand: list, cs, ce) -> int:
    """Move joined spawn events to a nearby call that is followed by a gap long enough to hold
    the wait (children's wall time + join lag). The skeleton's gaps already contain the time a
    parent spent waiting (in the trace the gap after a joined spawn IS the wait), so delaying the
    parent for every joined event counts that time twice. An event keeps its call when the gap
    after it suffices; otherwise the nearest free candidate within ``SPAWN_WINDOW`` whose gap
    suffices, else the one with the longest gap there. Returns the number of events moved."""
    K = len(calls)
    gap = np.append(cs[1:] - ce[:-1], np.inf)
    lat = ce - cs
    by = {}
    for i, sp in enumerate(placed):
        by.setdefault(sp["spawn_call"], []).append(i)
    used, moved = set(by), 0
    w = max(5, int(round(SPAWN_WINDOW * K)))
    for k0 in sorted(by):
        grp = by[k0]
        first = placed[grp[0]]
        if not first["join"]:
            continue
        need = max(placed[i]["start_offset_s"] + placed[i]["features"]["duration_s"] for i in grp) + first["join_lag_s"]
        if gap[k0] >= need:
            continue
        near = [k for k in cand if abs(k - k0) <= w and (k == k0 or k not in used)]
        fit = [k for k in near if gap[k] >= need]
        k1 = min(fit, key=lambda k: abs(k - k0)) if fit else max(near, key=lambda k: gap[k])
        if k1 == k0:
            continue
        shift = 0.0
        if first["start_in_stream"] and first["start_frac"] is not None:      # in-stream start: same fraction of the new call
            shift = -(1.0 - first["start_frac"]) * lat[k1] - first["start_offset_s"]
        for i in grp:
            placed[i] = {**placed[i], "spawn_call": k1, "start_offset_s": placed[i]["start_offset_s"] + shift}
        used.discard(k0)
        used.add(k1)
        moved += 1
    return moved


def _spawn(model: Model, root: Session, rng, cond: str, anchor, side_on: bool, compaction: str, tries: int,
           cap=None, fit_gaps: bool = True) -> list:
    """Stage 4 for one root: sample the spawns, build the child sessions, put them on the root's
    clock (joined events delay the root's later calls), set ``Call.spawns``. Returns the children
    in start order; ``root`` is modified in place."""
    from . import fanout as _fanout
    fm, calls = model.fanout, root.calls
    cand = _main_idx(calls)
    if anchor == "agent":
        cand = [i for i in cand if calls[i].tool_category == "agent"]
    want = root.features.get("children", np.nan) if root.features else np.nan
    force = None
    if cond in ("spawn", "count", "exact") and want == want:
        force = bool(want >= 1)
    pf = {"calls": float(len(calls))}
    specs = fm.sample(pf, calls, rng, force_spawn=force, candidates=cand)
    if cond == "count" and force and specs:
        for _ in range(max(int(tries) - 1, 0)):
            if len(specs) == int(round(want)):
                break
            alt = fm.sample(pf, calls, rng, force_spawn=True, candidates=cand)
            if alt and abs(np.log(len(alt) / want)) < abs(np.log(len(specs) / want)):
                specs = alt
    if cond == "exact" and force and specs:
        specs = _exact_count(fm, specs, int(round(want)), pf, calls, rng, cand)
    info = {"on": True, "bucket": fm.bucket(pf, len(calls)), "cond": cond, "anchor": anchor,
            "children": len(specs), "events": len({s["event"] for s in specs})}
    if model.profile != "native":
        info["assumption"] = "A1: Weka fan-out given the parent's call count is transferred to this trace"
    root.provenance["fanout"] = info
    if not specs:
        root.features = {**(root.features or {}), "children": 0.0, "max_live_children": 0.0}
        return []
    kids, placed = [], []
    for j, sp in enumerate(specs):
        x, donor, own = model.child.features(sp["features"], rng)
        cc, x, redraws = _draw_calls(model.child.calls, x, rng, compaction, cap, own)
        sinfo = {"donor": None, "n": 0}
        if side_on and model.side is not None:
            cc, sinfo = model.side.overlay(cc, rng, is_child=True, prefer=donor)
        if model.meta.get("burst_gap_s") is not None:
            _unlabel(cc)
        cc[0].kind = "subagent"
        s0, e0 = _clock(cc)
        placed.append({**sp, "features": {**sp["features"], "duration_s": float(e0.max() - s0.min())}})
        prov = {"row": donor, "fill": None, "profile": model.profile, "prompt_redraws": redraws, "side": sinfo,
                "fanout": {k: sp[k] for k in ("event", "spawn_call", "rank", "batch_size", "join", "start_in_stream",
                                              "model_rel", "bucket")},
                "spec": dict(sp["features"])}
        kids.append(Session(id=f"{root.id}.c{j}", parent_id=root.id, start_offset_s=0.0, features=x, calls=cc,
                            provenance=prov))
    cs, ce = _clock(calls)
    if fit_gaps:
        info["moved_events"] = _fit_gaps(placed, calls, cand, cs, ce)
        for kid, sp in zip(kids, placed):
            kid.provenance["fanout"]["spawn_call"] = sp["spawn_call"]
    P = _fanout.place(cs, ce, placed, apply_join=True)
    ns, ne = P["call_start"], P["call_end"]
    for k in range(1, len(calls)):
        calls[k].gap_before_s = float(ns[k] - ne[k - 1])
    info["join_delay_s"] = float(ns[-1] - cs[-1])
    for kid, sp, t0 in zip(kids, placed, P["child_start"]):
        kid.start_offset_s = float(max(t0, 0.0))
        calls[sp["spawn_call"]].spawns.append(kid.id)
    kids.sort(key=lambda s: s.start_offset_s)
    live = _fanout.max_overlap(P["child_start"], P["child_end"])
    root.features = {**(root.features or {}), "children": float(len(kids)), "max_live_children": float(live)}
    return kids


def _partners(pool, root: Session, kids: list, cfg, rng, wide: int = FILL_WIDE) -> dict:
    """Pool partner of every session of a tree: {session id: pool id}. ``fill.match`` draws among
    the ``cfg.k`` nearest pool sessions whatever call types they contain; a skeleton call whose
    type the partner lacks then falls to the simulated rule and misses its whole prompt. Here the
    ``wide`` nearest (within ``cfg.max_distance`` and the stretch limits) are ranked by the number
    of skeleton calls they leave without a pattern, and the partner is drawn among the ``cfg.k``
    nearest of those that leave the fewest. Sessions without an admissible candidate are left to
    ``fill_tree`` (which then falls back for them)."""
    from . import fill as _fill
    out = {}
    for s in [root, *kids]:
        K = len(s.calls)
        if not K:
            continue
        child = s.parent_id is not None
        typ = _fill.call_types(_fill.n_blocks([c.in_tokens for c in s.calls]), pool.side_tokens)
        feats = _fill.skeleton_features(s, False if child else bool(kids), pool.side_tokens)
        idx, dist = pool.distances(feats, child, cfg.features)
        if not len(idx):
            continue
        order = np.argsort(dist, kind="stable")[:wide]
        J = np.array([len(pool.entries[idx[i]].n) for i in order], float)
        ok = (dist[order] <= cfg.max_distance) & (K / np.maximum(J, 1) >= cfg.min_stretch) & (K / np.maximum(J, 1) <= cfg.max_stretch)
        order = order[ok]
        if not len(order):
            continue
        cnt = np.bincount(typ, minlength=_fill.N_TYPES)
        miss = np.array([cnt[np.bincount(pool.entries[idx[i]].typ, minlength=_fill.N_TYPES) == 0].sum() for i in order])
        best = order[miss == miss.min()][:max(int(cfg.k), 1)]
        out[s.id] = pool.entries[idx[int(best[rng.integers(len(best))])]].id
    return out


def _stage(opt, default: bool, have: bool, name: str) -> bool:
    if isinstance(opt, str) and opt == "auto":
        return default and have
    if opt and not have:
        raise ValueError(f"{name} was requested but the model has no such stage: fit with pool_df (stages=...)")
    return bool(opt)


def generate_sessions(model: Model, n: int, cond=None, seed: int = 0, weights=None, h: float | None = None,
                      compaction: str = "auto", tag: str = "gen", target=None, cond_mode: str = "donor",
                      min_ess: float | None = None, calibrate: str | None = None, *, fanout="auto", fill="auto",
                      side="auto", fanout_cond: str = "auto", fanout_anchor: str | None = None,
                      fill_cfg=None, namespace_start: int = 1, max_prompt="auto",
                      fanout_gaps: bool = True) -> list[Session]:
    """``n`` root sessions; with fan-out, every root is followed by its child sessions (start
    order), so the list is longer than ``n``. ``weights``: per-training-row sampling weights.

    Steering (W6, ``target.py``; all of it only changes WHICH training rows are drawn as donors):
    ``target``  a ``target.Target`` (or constraint, list, spec): the weights are solved by
                ``target.solve_weights`` on ``model.features``, starting from ``weights``.
    ``cond``    a bucket (``"calls > 50"``, ``{"duration_s": (600, 3600)}``, ``target.Bucket``):
                donors are restricted to the bucket. ``cond_mode="donor"`` stops there (the
                perturbed row may leave a bucket defined on a perturbed feature);
                ``cond_mode="reject"`` also redraws sampled rows that left the bucket.
    ``calibrate`` ``None``: the target holds on the weighted training rows. ``"rows"`` /
                ``"sessions"``: it is imposed on what the donors turn into (``pilot``), which
                removes the blur of the bootstrap / the bias of the call model on that statistic.
    A target or bucket that is outside the data or leaves fewer than ``min_ess`` effective donors
    raises ``target.TargetError``. Each session's provenance records ``target`` and ``cond``.

    ``compaction="auto"`` realises the sampled number of compactions; ``"hazard"`` lets the
    utilization hazard decide.

    Stages of the complete generator (a model fitted with ``pool_df``; module docstring). Each is
    "auto" (the profile's default), True or False:
    ``side``    side calls merged into every session (native: on; transfer: off).
    ``fanout``  subagent children (native: on; transfer: off, True = assumption A1).
                ``fanout_cond``: "model" = the fan-out model alone decides (bucket of the root's
                call count); "spawn" = whether the root spawns is x_s["children"] > 0, inherited
                from the donor row; "count" = also the number of children: the draw nearest to
                x_s["children"] among ``FANOUT_TRIES``; "exact" = exactly x_s["children"]
                children (events are added or removed, ``_exact_count``). "auto" = "model",
                except under steering (``cond`` / ``target``) in the native profile, where it
                is "count" so that fan-out buckets and targets reach the tree.
                ``fanout_gaps``: a spawn whose parent waits for the children is moved to a
                nearby call followed by a gap that can hold the wait (``_fit_gaps``); False =
                the sampled position is kept and the parent's later calls are delayed.
                ``fanout_anchor="agent"`` lets only calls whose tool category is "agent" spawn
                (transfer skeletons; off by default: in TraceLab 11% of such calls invoke a
                spawn tool).
    ``fill``    hash ids: "auto"/True/"matched" = transplant with the simulated fallback
                (``fill.FillConfig`` defaults or ``fill_cfg``), the partner being chosen among
                near pool sessions that have a pattern for the skeleton's call types
                (``_partners``); "nearest" = ``fill.match`` as it is (one of the k nearest);
                "random" = pattern of a random pool session; "simulated" = growing chain for
                every session; False = no ids.
                Ids are numbered per root tree: namespaces ``namespace_start``, +1, ...
    ``max_prompt`` a call sequence whose largest prompt exceeds the largest prompt of the training
                trace is redrawn for the same x_s (``PROMPT_TRIES``), then for the donor's own
                x_s (``provenance["prompt_fallback"] = "donor"``). "auto": native profile only
                (the Weka release contains no request above 990K tokens; the call model's
                compaction hazard has no data there and lets 9% of roots grow past it).
    ``provenance``: ``profile``; ``prompt_redraws``; ``side`` {donor, n}; ``fanout`` {on, bucket, cond, anchor,
    children, events, join_delay_s, assumption} on roots and {event, spawn_call, rank, batch_size,
    join, start_in_stream, model_rel, bucket} on children; ``spec`` (the child's sampled
    targets); and the fill's keys (``fill``, ``fill_reason``, ``pool_id``, ``distance``,
    ``stretch``, ``fill_default_calls``, ``namespace``). ``Session.features`` is x_s of the main
    chain as sampled, with ``children`` / ``max_live_children`` set to the realised values.
    """
    if cond_mode not in ("donor", "reject"):
        raise ValueError(cond_mode)
    steer = {}
    if cond is not None or target is not None:
        if model.features is None:
            raise ValueError("model.features is missing: refit with generate.fit to use cond / target")
        pil = pilot(model, calibrate, h=h, compaction=compaction) if calibrate and target is not None else None
        weights, _ = _target.resolve_weights(model.features, target=target, cond=cond, weights=weights, min_ess=min_ess,
                                             pilot=pil)
        if target is not None:
            steer["target"] = _target._as_target(target).describe()
        if cond is not None:
            steer["cond"] = _target.bucket_label(cond)
    native = model.profile == "native"
    side_on = _stage(side, native, model.side is not None, "side")
    fan_on = _stage(fanout, native, model.fanout is not None and model.child is not None, "fanout")
    if isinstance(fill, str) and fill == "auto":
        fill_mode = "matched" if model.pool is not None else None
    elif fill is True or fill == "matched":
        fill_mode = "matched"
    elif fill is False or fill is None:
        fill_mode = None
    elif fill in ("simulated", "random", "nearest"):
        fill_mode = fill
    else:
        raise ValueError(f"fill={fill!r}")
    if fill_mode in ("matched", "random", "nearest") and model.pool is None:
        raise ValueError("fill was requested but the model has no pool: fit with pool_df")
    if fanout_cond not in ("auto", "model", "spawn", "count", "exact"):
        raise ValueError(fanout_cond)
    if fanout_anchor not in (None, "agent"):
        raise ValueError(fanout_anchor)
    rng = np.random.default_rng(seed)
    if cond is not None and cond_mode == "reject":
        x, _ = _target.sample_in_bucket(model.sampler, n, rng, cond, model.features, weights=weights, h=h)
    else:
        x = model.sampler.sample(n, rng, weights=weights, h=h)
    cols = [c for c in phi.FEATURES if c in x]
    rows = x[cols].to_dict("records")
    prov = x["provenance"].tolist() if "provenance" in x else [{}] * len(x)
    tree = side_on or fan_on or fill_mode is not None
    cfg = None
    if fill_mode is not None:
        from . import fill as _fill
        cfg = copy.copy(fill_cfg) if fill_cfg is not None else _fill.FillConfig()
        if fill_mode in ("simulated", "random"):
            cfg.force = fill_mode
    capped = tree and (native if isinstance(max_prompt, str) and max_prompt == "auto" else bool(max_prompt))
    own = {}
    if capped and model.features is not None and "session_id" in model.features:
        own = dict(zip(model.features["session_id"], model.features[[c for c in cols if c in model.features]].to_dict("records")))
    out = []
    for i, xs in enumerate(rows):
        p = dict(prov[i]) if isinstance(prov[i], dict) else {}
        calls, used, redraws = _draw_calls(model.calls, xs, rng, compaction, model.meta.get("max_prompt") if capped else None,
                                           own.get(p.get("row")))
        if used is not xs:
            xs, p["prompt_fallback"] = used, "donor"
        p["fill"] = None
        p.update(steer)
        root = Session(id=f"{tag}-{seed}-{i}", parent_id=None, start_offset_s=0.0, features=xs,
                       calls=calls, provenance=p)
        if not tree:
            out.append(root)
            continue
        p["profile"] = model.profile
        p["prompt_redraws"] = redraws
        if native and model.meta.get("burst_gap_s") is not None:
            _unlabel(calls)
        if side_on and calls:
            root.calls, p["side"] = model.side.overlay(calls, rng, is_child=False, prefer=p.get("row"))
        kids = []
        if fan_on and root.calls:
            fc = fanout_cond
            if fc == "auto":
                ch = xs.get("children", np.nan)
                fc = "count" if native and ch == ch and steer else "model"
            kids = _spawn(model, root, rng, fc, fanout_anchor, side_on, compaction, FANOUT_TRIES,
                          model.meta.get("max_prompt_child") if capped else None, bool(fanout_gaps))
        else:
            p["fanout"] = {"on": False}
        if fill_mode is not None:
            c_i = cfg
            if fill_mode == "matched":
                c_i = copy.copy(cfg)
                c_i.partners = {**_partners(model.pool, root, kids, cfg, rng), **(cfg.partners or {})}
            out += _fill.fill_tree(root, kids, model.pool, rng, namespace_start + i, c_i)
        else:
            out += [root, *kids]
    return out
