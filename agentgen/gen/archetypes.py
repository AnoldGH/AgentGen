"""Client archetypes: features, clustering, Copilot mapping, per-cluster fits.

The Copilot paper (arXiv 2608.00101, Table "user types", Sec. 7/8) gives only
archetype shares and per-user medians, not distributions. So archetypes are
*clustered* from trace data, and the Copilot numbers are used only as
validation targets (``COPILOT_TYPES``), never as fitting inputs.

Pipeline
  1. ``session_features`` / ``user_features``: per session and per user
     tokens/turn (in+out summed over the turn's calls), calls/turn, tools/turn,
     tool mix (read / edit / exec / agent / other shares), turns/session,
     sessions/user, turns/user.
  2. ``cluster``: log1p + z-score, k-means for k in [k_min, k_max] scored by
     silhouette, plus a diagonal-covariance GMM (numpy EM) scored by BIC. The chosen k is the
     silhouette argmax (BIC recorded alongside; with ~50 users BIC usually
     prefers small k).
  3. ``map_to_copilot``: each cluster -> nearest Copilot type by log-space
     distance on medians (tools/turn, tokens/turn, turns/user, sessions/user),
     once on absolute values and once with both sides divided by their
     population medians (different agents/models change absolute token scales).
     Hungarian assignment when k <= 5, otherwise nearest neighbour.
  4. ``ArchetypeModel.fit`` fits a ``SkeletonParams`` per cluster (clusters with
     fewer than ``min_sessions`` sessions fall back to the pooled fit) plus
     cluster-level timing (sessions/user median, inter-session CV). ``to_yaml``
     writes every family and parameter.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

from .common import prepare_real
from .skeleton import SkeletonParams
from .timeline import fit_interarrival_cv

# Copilot Table (007-tools.tex, tab:user-types): share %, sessions, turns, tools/turn, tokens/turn.
COPILOT_TYPES = {
    "Readers":   {"share": 41.7, "sessions": 2, "turns": 6,  "tools_per_turn": 4.8,  "tokens_per_turn": 203e3},
    "Coders":    {"share": 30.4, "sessions": 5, "turns": 50, "tools_per_turn": 6.2,  "tokens_per_turn": 417e3},
    "Terminal":  {"share": 11.0, "sessions": 2, "turns": 7,  "tools_per_turn": 4.0,  "tokens_per_turn": 213e3},
    "Deep-loop": {"share": 9.2,  "sessions": 2, "turns": 6,  "tools_per_turn": 20.0, "tokens_per_turn": 1.1e6},
    "Chat-only": {"share": 7.6,  "sessions": 1, "turns": 2,  "tools_per_turn": 0.0,  "tokens_per_turn": 23e3},
}
MATCH_KEYS = [("tools_per_turn", "tools_per_turn"), ("tokens_per_turn", "tokens_per_turn"),
              ("turns_per_user", "turns"), ("sessions_per_user", "sessions")]

# Tool categories. Explicit names first (checked against TraceLab and Copilot-Azure
# top-40 tool names), then ordered regexes (first match wins).
TOOL_EXPLICIT = {
    "write_stdin": "exec", "wait": "exec", "bashoutput": "exec", "get_background_terminal_output": "exec",
    "get_file": "read", "get_files_in_project": "read", "get_projects_in_solution": "read",
    "get_symbols_by_name": "read", "get_currentfile": "read", "get_errors": "read",
    "get_output_window_logs": "read", "view_image": "read", "toolsearch": "read",
    "remove_file": "edit", "todowrite": "agent",
}
TOOL_CATS = {
    "agent": r"task|agent|spawn|todo|plan",
    "exec": r"bash|shell|exec|run|terminal|command|build|test|nuget",
    "edit": r"edit|write|patch|replace|create|insert|apply",
    "read": r"read|grep|glob|ls$|^ls|search|find|view|cat|fetch|list|open|web|symbol",
}


def tool_category(name: str) -> str:
    n = str(name).lower()
    if n in TOOL_EXPLICIT:
        return TOOL_EXPLICIT[n]
    for cat, pat in TOOL_CATS.items():
        if re.search(pat, n):
            return cat
    return "other"


# ------------------------------------------------------------------- features
def session_features(df: pd.DataFrame, prepared: bool = False) -> pd.DataFrame:
    d = df if prepared else prepare_real(df)
    d = d.copy()
    tl = d["tool_names"] if "tool_names" in d else pd.Series([None] * len(d))
    d["_ntools"] = tl.map(lambda v: len(v) if isinstance(v, (list, np.ndarray)) else 0)
    for cat in [*TOOL_CATS, "other"]:
        d[f"_t_{cat}"] = tl.map(lambda v, c=cat: sum(tool_category(x) == c for x in v)
                                if isinstance(v, (list, np.ndarray)) else 0)
    d["_tok"] = d["in_tokens"] + d["out_tokens"]
    d["_turn"] = d["turn_start"].cumsum()
    per_turn = d.groupby(["session_id", "_turn"]).agg(
        calls=("in_tokens", "size"), tools=("_ntools", "sum"), tokens=("_tok", "sum"))
    s = per_turn.groupby("session_id").agg(
        turns=("calls", "size"), calls_per_turn=("calls", "mean"),
        tools_per_turn=("tools", "mean"), tokens_per_turn=("tokens", "mean"))
    g = d.groupby("session_id")
    s["client_id"] = g["client_id"].first()
    tcol = "t_abs" if d["t_abs"].notna().all() else "t_rel"
    s["t_start"] = g[tcol].min()
    s["t_end"] = g[tcol].max()
    s["requests"] = g.size()
    tot = g["_ntools"].sum().replace(0, np.nan)
    for cat in [*TOOL_CATS, "other"]:
        s[f"mix_{cat}"] = (g[f"_t_{cat}"].sum() / tot).fillna(0.0)
    return s.reset_index()


SESSION_CLUSTER_COLS = ["turns", "calls_per_turn", "tools_per_turn", "tokens_per_turn",
                        "mix_read", "mix_edit", "mix_exec"]
USER_CLUSTER_COLS = ["sessions_per_user", "turns_per_user", "calls_per_turn", "tools_per_turn",
                     "tokens_per_turn", "mix_read", "mix_edit", "mix_exec"]


def user_features(sf: pd.DataFrame) -> pd.DataFrame:
    """Per-user medians over sessions (turn-weighted for per-turn quantities)."""
    def agg(g):
        w = g["turns"].to_numpy(float)
        out = {"sessions_per_user": len(g), "turns_per_user": float(g["turns"].sum())}
        for c in ["calls_per_turn", "tools_per_turn", "tokens_per_turn"]:
            out[c] = _wmedian(g[c].to_numpy(float), w)
        for c in [c for c in g.columns if c.startswith("mix_")]:
            out[c] = float(np.average(g[c], weights=g["requests"]))
        return pd.Series(out)
    return sf.groupby("client_id").apply(agg).reset_index()


def _wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


# ------------------------------------------------------------------ clustering
@dataclass
class ClusterResult:
    unit: str
    cols: list
    k: int
    labels: np.ndarray
    ids: np.ndarray
    scores: pd.DataFrame
    centers_median: pd.DataFrame
    stability_ari: float | None = None
    mapping: dict = field(default_factory=dict)


class _KMeans:
    """Minimal k-means (k-means++ init, Lloyd, best of n_init by inertia).

    sklearn's KMeans is avoided because on some Windows/MKL installs its
    threadpoolctl probe crashes (WinError 0xc06d007e). Exposes labels_/inertia_.
    """

    def __init__(self, k, n_init=10, random_state=0, max_iter=200):
        self.k, self.n_init, self.rs, self.max_iter = k, n_init, random_state, max_iter

    def fit(self, Z):
        rng = np.random.default_rng(self.rs)
        best = None
        for _ in range(self.n_init):
            C = Z[[rng.integers(len(Z))]]
            while len(C) < self.k:
                d2 = ((Z[:, None, :] - C[None]) ** 2).sum(-1).min(1)
                p = d2 / d2.sum() if d2.sum() > 0 else None
                C = np.vstack([C, Z[rng.choice(len(Z), p=p)]])
            for _ in range(self.max_iter):
                lab = ((Z[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
                C2 = np.array([Z[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(self.k)])
                if np.allclose(C2, C):
                    break
                C = C2
            inertia = float(((Z - C[lab]) ** 2).sum())
            if best is None or inertia < best[0]:
                best = (inertia, lab, C)
        self.inertia_, self.labels_, self.cluster_centers_ = best
        return self


def _silhouette(Z, lab) -> float:
    D = np.sqrt(((Z[:, None, :] - Z[None]) ** 2).sum(-1))
    ks = np.unique(lab)
    if len(ks) < 2:
        return float("nan")
    sil = np.zeros(len(Z))
    for i in range(len(Z)):
        same = lab == lab[i]
        if same.sum() <= 1:
            continue  # singleton clusters score 0 (sklearn convention)
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == k].mean() for k in ks if k != lab[i])
        sil[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(sil.mean())


def _gmm_diag_bic(Z, k, seed=0, n_init=3, iters=200, reg=1e-3) -> float:
    """BIC of a diagonal-covariance Gaussian mixture fitted by EM (best of n_init)."""
    n, dim = Z.shape
    rng = np.random.default_rng(seed)
    best = -np.inf
    for _ in range(n_init):
        mu = Z[rng.choice(n, k, replace=False)]
        var = np.tile(Z.var(0) + reg, (k, 1))
        w = np.full(k, 1.0 / k)
        prev = -np.inf
        for _ in range(iters):
            lp = (-0.5 * (((Z[:, None, :] - mu[None]) ** 2) / var[None] + np.log(2 * np.pi * var[None])).sum(-1)
                  + np.log(w)[None])
            m = lp.max(1, keepdims=True)
            ll = float((m[:, 0] + np.log(np.exp(lp - m).sum(1))).sum())
            r = np.exp(lp - m)
            r /= r.sum(1, keepdims=True)
            nk = r.sum(0) + 1e-10
            w = nk / n
            mu = (r.T @ Z) / nk[:, None]
            var = (r.T @ Z ** 2) / nk[:, None] - mu ** 2 + reg
            if ll - prev < 1e-6:
                break
            prev = ll
        best = max(best, ll)
    n_par = k * 2 * dim + (k - 1)
    return float(-2 * best + n_par * np.log(n))


def _design(X: pd.DataFrame):
    Z = np.log1p(X.clip(lower=0).to_numpy(float))
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd == 0] = 1.0
    return (Z - mu) / sd


def cluster(feat: pd.DataFrame, cols: list, id_col: str, unit: str, k_range=(2, 8),
            seed: int = 0, n_boot: int = 30, force_k: int | None = None) -> ClusterResult:
    from sklearn.metrics import adjusted_rand_score
    Z = _design(feat[cols])
    n = len(Z)
    rows = []
    kmax = min(k_range[1], n - 1)
    for k in range(k_range[0], kmax + 1):
        km = _KMeans(k, n_init=10, random_state=seed).fit(Z)
        sub = np.random.default_rng(seed).choice(n, min(n, 2000), replace=False)
        sil = _silhouette(Z[sub], km.labels_[sub]) if 1 < k < n else np.nan
        bic = _gmm_diag_bic(Z, k, seed=seed) if n > 2 * k else np.nan
        rows.append({"k": k, "silhouette": sil, "bic_gmm_diag": bic, "inertia": km.inertia_})
    scores = pd.DataFrame(rows)
    k = force_k or int(scores.loc[scores["silhouette"].idxmax(), "k"])
    km = _KMeans(k, n_init=20, random_state=seed).fit(Z)
    labels = _relabel_by_size(km.labels_)
    # bootstrap stability: re-cluster resampled users, ARI on the distinct resampled points
    rng = np.random.default_rng(seed)
    aris = []
    for b in range(n_boot):
        idx = np.unique(rng.choice(n, n, replace=True))
        if len(idx) <= k:
            continue
        kb = _KMeans(k, n_init=5, random_state=b).fit(Z[idx])
        aris.append(adjusted_rand_score(labels[idx], kb.labels_))
    med = feat.assign(cluster=labels).groupby("cluster")[cols].median()
    med["n"] = pd.Series(labels).value_counts().sort_index().to_numpy()
    med["share"] = med["n"] / med["n"].sum() * 100
    return ClusterResult(unit, cols, k, labels, feat[id_col].to_numpy(), scores, med,
                         float(np.mean(aris)) if aris else None)


def _relabel_by_size(lab):
    order = pd.Series(lab).value_counts().index.tolist()
    m = {old: new for new, old in enumerate(order)}
    return np.array([m[x] for x in lab])


def map_to_copilot(med: pd.DataFrame, pop_median: dict | None = None) -> dict:
    """Map clusters to Copilot types. Returns {mode: {cluster: (type, distance)}}."""
    from scipy.optimize import linear_sum_assignment
    types = list(COPILOT_TYPES)
    out = {}
    cop_pop = {ck: np.median([COPILOT_TYPES[t][ck] for t in types]) for _, ck in MATCH_KEYS}
    for mode in ("absolute", "relative"):
        C = np.zeros((len(med), len(types)))
        for i, (_, r) in enumerate(med.iterrows()):
            for j, t in enumerate(types):
                dist = 0.0
                for ok, ck in MATCH_KEYS:
                    if ok not in r:
                        continue
                    a, b = float(r[ok]), float(COPILOT_TYPES[t][ck])
                    if mode == "relative" and pop_median:
                        a, b = a / max(pop_median[ok], 1e-9), b / max(cop_pop[ck], 1e-9)
                    dist += (np.log1p(a) - np.log1p(b)) ** 2
                C[i, j] = np.sqrt(dist)
        if len(med) <= len(types):
            ri, ci = linear_sum_assignment(C)
            m = {int(med.index[i]): (types[j], float(C[i, j])) for i, j in zip(ri, ci)}
        else:
            m = {int(med.index[i]): (types[int(C[i].argmin())], float(C[i].min()))
                 for i in range(len(med))}
        out[mode] = m
    return out


# --------------------------------------------------------------- the model
@dataclass
class ArchetypeModel:
    pooled: SkeletonParams
    archetypes: dict  # name -> {"skeleton": SkeletonParams, "user_share", "session_share", ...}
    clustering: dict
    timing: dict

    @staticmethod
    def fit(train: pd.DataFrame, unit: str = "user", k: int | None = None, seed: int = 0,
            min_sessions: int = 20) -> "ArchetypeModel":
        d = prepare_real(train)
        sf = session_features(d, prepared=True)
        if unit == "user":
            uf = user_features(sf)
            cr = cluster(uf, USER_CLUSTER_COLS, "client_id", "user", seed=seed, force_k=k)
            lab_user = dict(zip(cr.ids, cr.labels))
            sf["cluster"] = sf["client_id"].map(lab_user)
            pop = {c: float(uf[c].median()) for c in uf.columns if c != "client_id"}
            user_counts = pd.Series(cr.labels).value_counts()
        else:
            cr = cluster(sf, SESSION_CLUSTER_COLS, "session_id", "session", seed=seed, force_k=k)
            sf["cluster"] = cr.labels
            # majority cluster per user gives the user-level share
            maj = sf.groupby("client_id")["cluster"].agg(lambda s: s.value_counts().index[0])
            user_counts = maj.value_counts()
            uf = user_features(sf)
            pop = {c: float(uf[c].median()) for c in uf.columns if c != "client_id"}
        # Copilot comparison always on user-level medians per cluster
        uf2 = user_features(sf)
        uf2["cluster"] = uf2["client_id"].map(sf.groupby("client_id")["cluster"].agg(
            lambda s: s.value_counts().index[0]))
        cmp_cols = ["sessions_per_user", "turns_per_user", "tools_per_turn", "tokens_per_turn"]
        med_user = uf2.groupby("cluster")[cmp_cols].median()
        cr.mapping = map_to_copilot(med_user, pop)
        pooled = SkeletonParams.fit(d, prepared=True)
        sess2c = dict(zip(sf["session_id"], sf["cluster"]))
        d["_c"] = d["session_id"].map(sess2c)
        archetypes = {}
        n_users = int(user_counts.sum())
        for c in sorted(sf["cluster"].unique()):
            dc = d[d["_c"] == c]
            ns = dc["session_id"].nunique()
            sk = SkeletonParams.fit(dc, prepared=True) if ns >= min_sessions else pooled
            sfc = sf[sf["cluster"] == c]
            spu = sfc.groupby("client_id").size()
            archetypes[f"A{int(c)}"] = {
                "skeleton": sk, "fallback_to_pooled": ns < min_sessions,
                "user_share": float(user_counts.get(c, 0) / max(n_users, 1)),
                "session_share": float(ns / sf.shape[0]),
                "median_sessions_per_user": float(spu.median()) if len(spu) else 1.0,
                "interarrival_cv": fit_interarrival_cv(sfc),
                "copilot_abs": cr.mapping["absolute"].get(int(c), (None, None))[0],
                "copilot_rel": cr.mapping["relative"].get(int(c), (None, None))[0],
                "user_medians": {k2: float(v) for k2, v in med_user.loc[c].items()} if c in med_user.index else {},
            }
        clustering = {"unit": unit, "k": cr.k, "features": cr.cols,
                      "selection": cr.scores.round(4).to_dict(orient="list"),
                      "bootstrap_ari": cr.stability_ari,
                      "population_medians": {k2: round(v, 3) for k2, v in pop.items()},
                      "mapping": {m: {f"A{c}": t for c, (t, _) in mm.items()} for m, mm in cr.mapping.items()}}
        timing = {"interarrival_cv_pooled": fit_interarrival_cv(sf)}
        model = ArchetypeModel(pooled, archetypes, clustering, timing)
        model._cr = cr
        model._sf = sf
        return model

    def to_yaml(self, path) -> None:
        doc = {"generator": "AgentGen v0 (agentgen.gen)",
               "note": ("Every distribution lists family, params, n and goodness of fit. "
                        "lognormal = log-moment fit accepted at KS<=0.05; otherwise empirical "
                        "inverse CDF. Counts: geometric vs negative binomial by AIC."),
               "clustering": self.clustering, "timing": self.timing,
               "pooled": self.pooled.to_dict(),
               "archetypes": {n: {**{k: v for k, v in a.items() if k != "skeleton"},
                                  "skeleton": a["skeleton"].to_dict()}
                              for n, a in self.archetypes.items()}}
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(_plain(doc), f, sort_keys=False, width=120)


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return o
