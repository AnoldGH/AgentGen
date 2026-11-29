"""W2: smoothed bootstrap of the per-session feature vector x_s.

    s = fit_sampler(train_features, k=..., h=...)          # train_features: phi.session_features(...)
    x = s.sample(n, rng, weights=None)                      # DataFrame: FEATURES (+ aux) + provenance
    select_bandwidth(train_features, groups=client_id)      # (k, ridge, h) by held-out log-likelihood

The sampler draws a real training row (the donor; ``weights`` are per-row sampling weights, the
hook for the target-Phi reweighting of W6) and perturbs it along the LOCAL shape of the data.
``h = 0`` returns donor rows unchanged (replay).

Transformed space (one coordinate per feature; ``kind`` in ``feature_kind``)
----------------------------------------------------------------------------
count1  turns, calls            log(n). At sampling time the centre is dequantized, log(n + u) with
                                u ~ U(-0.5, 0.5), and the result is rounded: with no noise this
                                returns n, and small counts stay sticky.
count0  compactions, children,  log(1 + n), same dequantization and rounding. An exact 0 at the
        max_live_children       donor is structural and is inherited (see constraints).
pos     duration_s, tool_wait_med_s, human_pause_med_s : log(x + 0.01 s)
        new_tokens_med, first_prompt, out_tokens_med, aux columns such as total_tokens : log(x + 1)
                                Back: max(exp(z) - c, 0). Exact zeros (< 0.5% of rows) are part of
                                the continuum: they map to log(c) and may move off zero.
share   tool_share_*            sqrt(share) (variance stabilizing for proportions, finite at 0 and
                                1). Back: square, zeros of the donor stay zero, renormalize to
                                sum 1 over the donor's support (a one-hot mix stays one-hot).
unit    cacheable_share         logit, clipped to [1e-4, 1 - 1e-4]. Exact 0 or 1 at the donor is
                                inherited (0 is the single-call regime).
cat     provider                never perturbed: copied from the donor, and neighbours are only
                                searched among rows of the same provider.
Every coordinate is divided by its training standard deviation before distances are taken.

NaN. A NaN feature is "not defined for this session" (no second turn, no tool call, source
without parent links). The NaN pattern, together with provider, defines a STRATUM. Neighbours are
searched inside the donor's stratum only, on the coordinates defined there, and the sample
inherits the donor's NaN pattern. Nothing is imputed.

Perturbation (``method``)
-------------------------
"knn_cov"  z' = z_donor + h * e,  e ~ N(0, C_donor + ridge^2 I)  in standardized coordinates, with
           C_donor the covariance of the donor and its k nearest neighbours (same stratum). Drawn
           without any factorization as e = sum_j w_j (z_j - zbar) / sqrt(m - 1) + ridge * eps.
           The small isotropic ``ridge`` keeps the law non-degenerate where a neighbourhood is flat.
           Options. ``tail_cap`` (default 1): the noise of donor i is multiplied by
           g_i = min(1, tail_cap * median radius of the stratum / radius_i), radius = rms distance
           to the k neighbours. kNN neighbourhoods are wide exactly where data are sparse, i.e. for
           the few largest sessions, and log-noise there inflates the request share of the top
           sessions; the cap gives isolated rows no more noise than a typical row (None: off).
           ``shrink``: variance-preserving form z' = zbar + (z - zbar + h e) / sqrt(1 + h^2)
           (Silverman's shrunk smoothed bootstrap, applied locally); as h grows it tends to a
           draw from the local Gaussian instead of blowing up. Off by default.
"interp"   z' = z_donor + lam * (z_j - z_donor), j uniform among the k neighbours, lam ~ U(0, h)
           (SMOTE-like; h <= 1 keeps the sample on the segment). No ridge, no density.

Validity constraints (``enforce_constraints``; all hold on every real TraceLab session)
----------------------------------------------------------------------------------------
* The discrete regime is inherited from the donor, so that the NaN pattern stays truthful:
  calls == 1 stays 1 (then turns = 1, compactions = 0, cacheable_share = 0; only duration, first
  prompt and output size move); turns == 1 stays 1, turns >= 2 stays >= 2 (human_pause defined
  iff turns >= 2); calls == turns stays so, calls > turns stays so (tool_wait defined iff
  calls > turns). Hence calls >= turns >= 1 always.
* compactions and children are positive only where the donor has them; compactions <=
  (calls - 1) // 2; max_live_children in [1, children] when children >= 1, else 0.
* tool shares in [0, 1], summing to 1 where defined; cacheable_share in [0, 1].
* duration_s >= ceil((calls - turns) / 2) * tool_wait_med_s + ceil((turns - 1) / 2) *
  human_pause_med_s (at least half of the gaps are at or above their median). A violating sample
  has its duration raised to the bound.
* aux ``total_tokens`` (carried because the joint metric needs tokens per turn): equal to
  first_prompt + out_tokens_med for a single call, never below that otherwise.

Bandwidth selection (``heldout_loglik``, ``select_bandwidth``)
--------------------------------------------------------------
Before rounding and constraints, "knn_cov" draws from a mixture of Gaussians, one per training
row. Its density on held-out rows is the criterion; it is -inf at h = 0 and falls again when h
oversmooths. It is evaluated on the CONTINUOUS coordinates only (pos, unit, dequantized counts;
the marginal of a Gaussian mixture on a subset of coordinates is the mixture of the sub-blocks,
so this is exact for those coordinates). Tool shares and compaction/children counts are left
out: their point masses at 0 and 1 make a density criterion unbounded as h -> 0. Coordinates that
are constant inside a training stratum are dropped as well. Folds are by developer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .phi import FEATURES, TOOL_SHARE

SECONDS = ("duration_s", "tool_wait_med_s", "human_pause_med_s")
COUNT1 = ("turns", "calls")
COUNT0 = ("compactions", "children", "max_live_children")
UNIT = ("cacheable_share",)
CAT = ("provider",)
UNIT_EPS = 1e-4
METHODS = ("knn_cov", "interp")
DEFAULT_AUX = ("total_tokens",)
# defaults chosen in experiments/sessions/SAMPLER_NOTES.md
DEFAULT_K = 20
DEFAULT_H = 1.5
DEFAULT_RIDGE = 0.1
DEFAULT_TAIL_CAP = 1.0


def feature_kind(col: str) -> tuple:
    """(kind, offset) of a column: see the module docstring."""
    if col in COUNT1:
        return "count1", 0.0
    if col in COUNT0:
        return "count0", 1.0
    if col in TOOL_SHARE:
        return "share", 0.0
    if col in UNIT:
        return "unit", 0.0
    if col in CAT:
        return "cat", 0.0
    return "pos", (0.01 if col in SECONDS else 1.0)


def _forward(x: np.ndarray, kind: str, c: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "count1":
            return np.log(np.maximum(x, 0.5))
        if kind == "count0":
            return np.log(np.maximum(x + 1.0, 0.5))
        if kind == "pos":
            return np.log(np.maximum(x, 0.0) + c)
        if kind == "share":
            return np.sqrt(np.clip(x, 0.0, 1.0))
        if kind == "unit":
            p = np.clip(x, UNIT_EPS, 1.0 - UNIT_EPS)
            return np.log(p / (1.0 - p))
    return x


def _backward(z: np.ndarray, kind: str, c: float) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    with np.errstate(invalid="ignore", over="ignore"):
        if kind == "count1":
            return np.maximum(np.rint(np.exp(np.minimum(z, 40.0))), 1.0)
        if kind == "count0":
            return np.maximum(np.rint(np.exp(np.minimum(z, 40.0)) - 1.0), 0.0)
        if kind == "pos":
            return np.maximum(np.exp(np.minimum(z, 60.0)) - c, 0.0)
        if kind == "share":
            return np.maximum(z, 0.0) ** 2
        if kind == "unit":
            return 1.0 / (1.0 + np.exp(-z))
    return z


def _knn(Zs: np.ndarray, k: int, chunk: int = 512) -> np.ndarray:
    """Indices of the k nearest other rows (brute force); -1 where the set has fewer rows."""
    n = len(Zs)
    out = np.full((n, k), -1, dtype=np.int64)
    kk = min(k, n - 1)
    if kk <= 0:
        return out
    sq = (Zs ** 2).sum(1)
    for i in range(0, n, chunk):
        a = Zs[i:i + chunk]
        d = sq[i:i + chunk, None] - 2.0 * a @ Zs.T + sq[None, :]
        d[np.arange(len(a)), np.arange(i, i + len(a))] = np.inf
        if kk < n - 1:
            part = np.argpartition(d, kk - 1, axis=1)[:, :kk]
        else:
            part = np.argsort(d, axis=1)[:, :kk]
        o = np.argsort(np.take_along_axis(d, part, 1), axis=1)
        out[i:i + chunk, :kk] = np.take_along_axis(part, o, 1)
    return out


@dataclass
class Sampler:
    cols: list                 # numeric columns that are perturbed (FEATURES without cat, + aux)
    kinds: list                # (kind, offset) per column
    X: np.ndarray              # raw training values, (n, d)
    Zs: np.ndarray             # transformed and standardized, NaN -> 0
    nan: np.ndarray            # NaN mask of X
    scale: np.ndarray          # training sd of each transformed coordinate
    stratum: np.ndarray        # stratum code per row
    nbr: np.ndarray            # (n, k) neighbour indices inside the stratum, -1 padded
    cat: dict                  # categorical columns, copied from the donor
    ids: np.ndarray            # donor ids reported in provenance
    k: int
    h: float
    ridge: float
    method: str
    shrink: bool = False       # variance-preserving form of "knn_cov" (module docstring)
    gain: np.ndarray | None = None  # per-row noise factor in (0, 1] from ``tail_cap`` (None: 1 everywhere)
    tail_cap: float | None = None
    passthrough: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.X)

    @property
    def columns(self) -> list:
        """Output columns in order: FEATURES that were given, then aux."""
        feat = [c for c in FEATURES if c in self.cols or c in self.cat]
        return feat + [c for c in self.cols if c not in FEATURES]

    # ------------------------------------------------------------------ sampling
    def _chunk(self, chunk: int) -> int:
        """Rows per batch so that the (rows, K+1, d) neighbour block stays near 50 MB."""
        return max(1, min(chunk, int(6e6 // ((self.nbr.shape[1] + 1) * max(len(self.cols), 1)))))

    def _points(self, donor: np.ndarray):
        """Donor + neighbours, standardized: (N, K+1, d) points, validity mask, count m."""
        idx = self.nbr[donor]
        valid = idx >= 0
        P = self.Zs[np.concatenate([donor[:, None], np.where(valid, idx, donor[:, None])], axis=1)]
        vm = np.concatenate([np.ones((len(donor), 1), bool), valid], axis=1)
        return P, vm, vm.sum(1)

    def _centre(self, donor: np.ndarray, rng) -> np.ndarray:
        """Standardized donor coordinates with dequantized counts."""
        Zc = self.Zs[donor].copy()
        for j, (kind, c) in enumerate(self.kinds):
            if kind in ("count1", "count0"):
                x = np.nan_to_num(self.X[donor, j]) + rng.uniform(-0.5, 0.5, len(donor))
                Zc[:, j] = _forward(x, kind, c) / self.scale[j]
        return Zc

    def sample(self, n: int, rng=None, weights=None, h: float | None = None, method: str | None = None,
               shrink: bool | None = None, chunk: int = 2048) -> pd.DataFrame:
        """``n`` new feature vectors. ``weights``: per-training-row sampling weights (any
        non-negative scale). ``h`` / ``method`` override the fitted settings. The ``provenance``
        column holds {"row": donor id, "h": h, "k": k, "method": method}; ``donor`` is the donor's
        positional index in the training frame."""
        rng = np.random.default_rng(rng)
        h = self.h if h is None else float(h)
        method = self.method if method is None else method
        shrink = self.shrink if shrink is None else bool(shrink)
        if method not in METHODS:
            raise ValueError(method)
        if h < 0:
            raise ValueError("h must be >= 0")
        p = None
        if weights is not None:
            p = np.asarray(weights, dtype=float)
            if p.shape != (self.n,) or (p < 0).any() or not np.isfinite(p).all() or p.sum() <= 0:
                raise ValueError("weights: one finite non-negative weight per training row, not all zero")
            p = p / p.sum()
        donor = rng.choice(self.n, size=int(n), p=p)
        out = self.X[donor].copy()
        if h > 0 and n > 0:
            chunk = self._chunk(chunk)
            for a in range(0, len(donor), chunk):
                d = donor[a:a + chunk]
                Zc = self._centre(d, rng)
                P, vm, m = self._points(d)
                if method == "knn_cov":
                    mean = (P * vm[:, :, None]).sum(1) / m[:, None]
                    M = (P - mean[:, None, :]) * vm[:, :, None]
                    w = rng.standard_normal(vm.shape)
                    e = np.einsum("nk,nkd->nd", w, M) / np.sqrt(np.maximum(m - 1, 1))[:, None]
                    e += self.ridge * rng.standard_normal(e.shape)
                    if self.gain is not None:
                        e *= self.gain[d][:, None]
                    if shrink:
                        Z = mean + (Zc - mean + h * e) / np.sqrt(1.0 + h * h)
                    else:
                        Z = Zc + h * e
                else:
                    u = rng.random(len(d))
                    nv = m - 1
                    j = 1 + np.minimum((u * np.maximum(nv, 1)).astype(np.int64), np.maximum(nv - 1, 0))
                    j = np.where(nv > 0, j, 0)
                    target = P[np.arange(len(d)), j]
                    lam = rng.uniform(0.0, h, len(d))[:, None]
                    Z = Zc + lam * (target - self.Zs[d])
                Z = Z * self.scale
                for jcol, (kind, c) in enumerate(self.kinds):
                    out[a:a + chunk, jcol] = _backward(Z[:, jcol], kind, c)
            out[self.nan[donor]] = np.nan
            out = enforce_constraints(out, self.X[donor], self.cols)
        df = pd.DataFrame(out, columns=self.cols)
        for c, v in self.cat.items():
            df[c] = v[donor]
        df = df[self.columns]
        for c, v in self.passthrough.items():
            df[c] = v[donor]
        df["donor"] = donor
        df["provenance"] = [{"row": r, "h": h, "k": self.k, "method": method, "shrink": bool(shrink and method == "knn_cov")}
                            for r in self.ids[donor]]
        return df

    # ---------------------------------------------------------------- likelihood
    def loglik_dims(self) -> np.ndarray:
        return np.array([kind in ("count1", "pos", "unit") for kind, _ in self.kinds])

    def local_cov(self, rows: np.ndarray, dims: np.ndarray, chunk: int = 2048) -> tuple:
        """(C_i + ridge^2 I, neighbourhood mean) on the given coordinates, standardized units:
        (len(rows), d, d) and (len(rows), d)."""
        out = np.empty((len(rows), len(dims), len(dims)))
        mu = np.empty((len(rows), len(dims)))
        chunk = self._chunk(chunk)
        for a in range(0, len(rows), chunk):
            P, vm, m = self._points(rows[a:a + chunk])
            P = P[:, :, dims]
            mean = (P * vm[:, :, None]).sum(1) / m[:, None]
            M = (P - mean[:, None, :]) * vm[:, :, None]
            C = np.einsum("nkd,nke->nde", M, M) / np.maximum(m - 1, 1)[:, None, None]
            C = C + self.ridge ** 2 * np.eye(len(dims))
            if self.gain is not None:
                C = C * (self.gain[rows[a:a + chunk]] ** 2)[:, None, None]
            out[a:a + chunk] = C
            mu[a:a + chunk] = mean
        return out, mu


def enforce_constraints(out: np.ndarray, donor: np.ndarray, cols: list) -> np.ndarray:
    """Validity constraints of the module docstring. ``out``: perturbed raw values (NaN pattern
    already that of the donor), ``donor``: the donors' raw values, same shape."""
    ix = {c: j for j, c in enumerate(cols)}

    def has(*names):
        return all(nm in ix for nm in names)

    def col(name):
        return out[:, ix[name]]
    single = np.zeros(len(out), bool)
    if has("calls"):
        d_calls = donor[:, ix["calls"]]
        single = d_calls == 1
        calls = np.maximum(col("calls"), 1.0)
        if has("turns"):
            d_turns = donor[:, ix["turns"]]
            known = ~np.isnan(d_turns)
            turns = np.where(d_turns == 1, 1.0, np.maximum(col("turns"), 2.0))
            turns = np.where(known, turns, np.nan)
            tk = np.nan_to_num(turns, nan=1.0)
            calls = np.where(known & (d_calls == d_turns), tk, np.maximum(calls, tk + 1.0))
            out[:, ix["turns"]] = np.where(single & known, 1.0, turns)
        else:
            calls = np.maximum(calls, 2.0)
        calls = np.where(single, 1.0, calls)
        out[:, ix["calls"]] = calls
    # zero / one inheritance
    for name in (*COUNT0, *UNIT):
        if name in ix:
            d = donor[:, ix[name]]
            v = col(name)
            if name in COUNT0:
                v = np.where(d == 0, 0.0, np.maximum(v, 1.0))
            else:
                v = np.where((d == 0) | (d == 1), d, np.clip(v, 0.0, 1.0))
            out[:, ix[name]] = v
    if has("compactions", "calls"):
        cap = np.maximum(np.floor((col("calls") - 1) / 2), 0.0)
        out[:, ix["compactions"]] = np.minimum(col("compactions"), cap)
    if has("children", "max_live_children"):
        ch = col("children")
        ml = np.where(ch >= 1, np.clip(col("max_live_children"), 1.0, np.maximum(ch, 1.0)), 0.0)
        keep = np.isnan(ch) | np.isnan(donor[:, ix["max_live_children"]])   # NaN stays NaN
        out[:, ix["max_live_children"]] = np.where(keep, col("max_live_children"), ml)
    # tool mix: donor support, renormalized
    sh = [ix[c] for c in TOOL_SHARE if c in ix]
    if sh:
        d = donor[:, sh]
        v = np.where(d == 0, 0.0, np.clip(out[:, sh], 0.0, None))
        tot = np.nansum(v, axis=1, keepdims=True)
        dtot = np.nansum(d, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.where(tot > 0, v / tot * np.where(dtot > 0, dtot, 1.0), d)
        out[:, sh] = np.where(np.isnan(d) | single[:, None], d, v)
    # duration against the gaps
    if has("duration_s", "calls", "turns", "tool_wait_med_s", "human_pause_med_s"):
        out[:, ix["duration_s"]] = np.fmax(col("duration_s"), duration_lower_bound(
            col("calls"), col("turns"), col("tool_wait_med_s"), col("human_pause_med_s")))
    if has("first_prompt"):
        out[:, ix["first_prompt"]] = np.rint(col("first_prompt"))
    if has("total_tokens", "first_prompt", "out_tokens_med"):
        lo = col("first_prompt") + col("out_tokens_med")
        out[:, ix["total_tokens"]] = np.where(single, lo, np.rint(np.fmax(col("total_tokens"), lo)))
    return out


def duration_lower_bound(calls, turns, tool_wait_med, human_pause_med) -> np.ndarray:
    """ceil(#tool gaps / 2) * median tool wait + ceil(#human gaps / 2) * median human pause.
    NaN turns (no turn information) or NaN medians contribute 0."""
    calls, turns = np.asarray(calls, float), np.asarray(turns, float)
    t = np.where(np.isnan(turns), calls, turns)
    return (np.ceil(np.maximum(calls - t, 0) / 2) * np.nan_to_num(np.asarray(tool_wait_med, float))
            + np.ceil(np.maximum(t - 1, 0) / 2) * np.nan_to_num(np.asarray(human_pause_med, float)))


def check_validity(x: pd.DataFrame, tol: float = 1e-9) -> dict:
    """Share of rows violating each validity constraint (all 0 for real TraceLab features)."""
    g = {c: x[c].to_numpy(float) for c in x.columns if c in FEATURES}
    calls, turns = g["calls"], g["turns"]
    tk = ~np.isnan(turns)
    v = {"calls_lt_turns": float((calls[tk] < turns[tk]).mean()) if tk.any() else 0.0,
         "turns_lt_1": float((turns[tk] < 1).mean()) if tk.any() else 0.0,
         "non_integer_counts": float(((calls != np.rint(calls)) | (tk & (turns != np.rint(turns)))).mean())}
    sh = np.column_stack([g[c] for c in TOOL_SHARE])
    ok = ~np.isnan(sh).any(1)
    v["share_range"] = float(((sh[ok] < -tol) | (sh[ok] > 1 + tol)).any(1).mean()) if ok.any() else 0.0
    v["share_sum"] = float((np.abs(sh[ok].sum(1) - 1) > 1e-6).mean()) if ok.any() else 0.0
    cs = g["cacheable_share"]
    v["cacheable_range"] = float(((cs < 0) | (cs > 1)).mean())
    v["nan_new_tokens"] = float((np.isnan(g["new_tokens_med"]) != (calls == 1)).mean())
    v["nan_human_pause"] = float((np.isnan(g["human_pause_med_s"])[tk] != (turns[tk] == 1)).mean()) if tk.any() else 0.0
    v["nan_tool_wait"] = float((np.isnan(g["tool_wait_med_s"])[tk] != (calls[tk] == turns[tk])).mean()) if tk.any() else 0.0
    lb = duration_lower_bound(calls, turns, g["tool_wait_med_s"], g["human_pause_med_s"])
    v["duration_lt_gaps"] = float((g["duration_s"] < lb * (1 - 1e-9) - 1e-6).mean())
    v["compactions_cap"] = float((g["compactions"] > np.maximum(np.floor((calls - 1) / 2), 0)).mean())
    v["single_call_shape"] = float(((calls == 1) & ((g["compactions"] != 0) | (cs != 0))).mean())
    return v


def fit_sampler(train_features: pd.DataFrame, k: int = DEFAULT_K, h: float = DEFAULT_H,
                ridge: float = DEFAULT_RIDGE, method: str = "knn_cov", shrink: bool = False,
                tail_cap: float | None = DEFAULT_TAIL_CAP, aux=DEFAULT_AUX, id_col: str = "session_id", passthrough=()) -> Sampler:
    """Fit on one row per training session (``phi.session_features``; any subset of ``FEATURES``
    that includes calls, plus optional positive ``aux`` columns that are perturbed with the rest,
    by default total_tokens when present). ``passthrough`` columns are copied from the donor.
    Columns that are NaN on every row (e.g. children on TraceLab) stay NaN."""
    if method not in METHODS:
        raise ValueError(method)
    f = train_features.reset_index(drop=True)
    if "calls" not in f:
        raise ValueError("train_features needs at least the 'calls' column")
    cols = [c for c in FEATURES if c in f and c not in CAT] + [c for c in aux if c in f and c not in FEATURES]
    kinds = [feature_kind(c) for c in cols]
    X = f[cols].to_numpy(float)
    nan = np.isnan(X)
    Z = np.column_stack([_forward(X[:, j], kd, c) for j, (kd, c) in enumerate(kinds)])
    Z[nan] = np.nan
    with np.errstate(invalid="ignore"):
        sd = np.array([np.nanstd(Z[:, j]) if (~nan[:, j]).any() else 1.0 for j in range(len(cols))])
    scale = np.where(sd > 0, sd, 1.0)
    Zs = np.nan_to_num(Z / scale, nan=0.0)
    cat = {c: f[c].to_numpy(float) for c in CAT if c in f}
    key = np.column_stack([nan.astype(float)] + [np.nan_to_num(v, nan=-1.0) for v in cat.values()])
    _, stratum = np.unique(key, axis=0, return_inverse=True)
    stratum = np.asarray(stratum).ravel()
    k = int(k)
    width = max(1, min(k, int(np.bincount(stratum).max()) - 1))   # no stratum has more neighbours than this
    nbr = np.full((len(f), width), -1, dtype=np.int64)
    for s in np.unique(stratum):
        rows = np.flatnonzero(stratum == s)
        act = ~nan[rows[0]]
        loc = _knn(Zs[np.ix_(rows, act)], width)
        nbr[rows] = np.where(loc >= 0, rows[np.maximum(loc, 0)], -1)
    if k <= 0:
        nbr[:] = -1
    gain = None
    if tail_cap is not None:
        # neighbourhood radius: rms distance to the neighbours per defined coordinate, relative to
        # the median radius of the stratum
        valid = nbr >= 0
        d2 = ((Zs[np.where(valid, nbr, np.arange(len(f))[:, None])] - Zs[:, None, :]) ** 2).sum(-1)
        rad = np.sqrt((d2 * valid).sum(1) / np.maximum(valid.sum(1), 1) / np.maximum((~nan).sum(1), 1))
        med = pd.Series(rad).groupby(stratum).transform("median").to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            gain = np.where(rad > 0, np.minimum(1.0, float(tail_cap) * med / rad), 1.0)
    ids = f[id_col].to_numpy() if id_col in f else np.arange(len(f))
    return Sampler(cols=cols, kinds=kinds, X=X, Zs=Zs, nan=nan, scale=scale, stratum=stratum, nbr=nbr, cat=cat,
                   ids=ids, k=k, h=float(h), ridge=float(ridge), method=method, shrink=bool(shrink), gain=gain, tail_cap=tail_cap,
                   passthrough={c: f[c].to_numpy() for c in passthrough if c in f})


# ----------------------------------------------------------------- bandwidth selection
def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = a.max(axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.log(np.exp(a - m).sum(axis=axis)) + np.squeeze(m, axis)


def heldout_loglik(s: Sampler, test_features: pd.DataFrame, hs, seed: int = 0, chunk: int = 256) -> pd.DataFrame:
    """Held-out log-density of the "knn_cov" mixture for each bandwidth in ``hs``.

    Returns one row per h: ``ll`` = mean log-density per covered held-out row (natural log, on
    the continuous standardized coordinates of the row's stratum, weighted by the stratum's
    training share), ``n`` = covered rows, ``coverage`` = share of held-out rows whose stratum
    exists in training (the others have density 0 under any h and are left out of the mean).
    """
    hs = np.asarray(list(hs), dtype=float)
    rng = np.random.default_rng(seed)
    t = test_features.reset_index(drop=True)
    Xt = np.column_stack([t[c].to_numpy(float) if c in t else np.full(len(t), np.nan) for c in s.cols])
    nant = np.isnan(Xt)
    cont = s.loglik_dims()

    def dequant(X):
        X = X.copy()
        for j, (kind, _) in enumerate(s.kinds):
            if kind == "count1":
                X[:, j] = X[:, j] + rng.uniform(-0.5, 0.5, len(X))
        return X
    Zt = np.column_stack([_forward(v, kd, c) for v, (kd, c) in zip(dequant(Xt).T, s.kinds)]) / s.scale
    Ztr = np.column_stack([_forward(v, kd, c) for v, (kd, c) in zip(dequant(s.X).T, s.kinds)]) / s.scale
    catt = {c: (t[c].to_numpy(float) if c in t else np.full(len(t), np.nan)) for c in s.cat}
    tot = np.zeros(len(hs))
    n_cov = 0
    for st in np.unique(s.stratum):
        rows = np.flatnonzero(s.stratum == st)
        r0 = rows[0]
        m = (nant == s.nan[r0]).all(1)
        for c, v in s.cat.items():
            a, b = v[r0], catt[c]
            m &= np.isnan(b) if np.isnan(a) else (b == a)
        if not m.any():
            continue
        act = ~s.nan[r0] & cont
        act &= np.array([np.ptp(s.X[rows, j]) > 0 if act[j] else False for j in range(len(s.cols))])
        dims = np.flatnonzero(act)
        Y = Zt[np.ix_(np.flatnonzero(m), dims)]
        n_cov += len(Y)
        logw = np.log(len(rows) / s.n)
        if len(dims) == 0:
            tot += logw * len(Y)
            continue
        d = len(dims)
        # with u = y - mean_i and v = z_i - mean_i the centre is mean_i + v / c (c = 1 without shrinkage,
        # sqrt(1 + h^2) with it), so the quadratic form for every h follows from three terms
        quu = np.empty((len(rows), len(Y)))
        quv = np.empty((len(rows), len(Y)))
        qvv = np.empty(len(rows))
        logdet = np.empty(len(rows))
        for a in range(0, len(rows), chunk):
            rr = rows[a:a + chunk]
            C, mu = s.local_cov(rr, dims)
            logdet[a:a + chunk] = np.linalg.slogdet(C)[1]
            Ci = np.linalg.inv(C)
            u = Y[None, :, :] - mu[:, None, :]
            v = Ztr[np.ix_(rr, dims)] - mu
            uC = np.matmul(u, Ci)
            quu[a:a + chunk] = (uC * u).sum(-1)
            quv[a:a + chunk] = (uC * v[:, None, :]).sum(-1)
            qvv[a:a + chunk] = (np.matmul(v[:, None, :], Ci)[:, 0, :] * v).sum(-1)
        for i, h in enumerate(hs):
            if h <= 0:
                tot[i] = -np.inf
                continue
            c = np.sqrt(1.0 + h * h) if s.shrink else 1.0
            maha = (c / h) ** 2 * (quu - 2.0 * quv / c + qvv[:, None] / c ** 2)
            lg = -0.5 * maha - 0.5 * logdet[:, None] - d * np.log(h / c) - 0.5 * d * np.log(2 * np.pi)
            tot[i] += (_logsumexp(lg, 0) - np.log(len(rows)) + logw).sum()
    return pd.DataFrame({"h": hs, "ll": tot / max(n_cov, 1), "n": n_cov, "coverage": n_cov / max(len(t), 1)})


def developer_folds(groups, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold index per row; all rows of a group (developer) share a fold. Groups are dealt to
    folds in decreasing size after a seeded shuffle, which balances fold sizes."""
    g = pd.Series(np.asarray(groups, dtype=object))
    sizes = g.value_counts()
    names = np.array(sorted(sizes.index, key=str), dtype=object)
    np.random.default_rng(seed).shuffle(names)
    names = sorted(names, key=lambda u: -sizes[u])
    load = np.zeros(n_folds)
    fold = {}
    for u in names:
        j = int(np.argmin(load))
        fold[u] = j
        load[j] += sizes[u]
    return g.map(fold).to_numpy()


def select_bandwidth(features: pd.DataFrame, groups=None, hs=(0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0),
                     ks=(10, 20, 50, 100), ridges=(0.05, 0.1, 0.2), n_folds: int = 5, seed: int = 0,
                     shrink: bool = False, tail_cap: float | None = DEFAULT_TAIL_CAP, aux=DEFAULT_AUX) -> tuple:
    """Cross-validated held-out log-likelihood over (k, ridge, h), folds by ``groups`` (default:
    the ``client_id`` column). Returns (best, table): ``best`` = {"k", "ridge", "h", "ll"}, the
    setting with the highest pooled mean log-density per held-out row; ``table`` has one row per
    (k, ridge, h) with ``ll`` and ``ll_se`` (standard error over folds of the per-fold mean)."""
    f = features.reset_index(drop=True)
    groups = f["client_id"].to_numpy() if groups is None else np.asarray(groups)
    fold = developer_folds(groups, n_folds, seed)
    rows = []
    for j in range(n_folds):
        tr, te = f[fold != j], f[fold == j]
        if len(tr) < 3 or len(te) == 0:
            continue
        for k in ks:
            base = fit_sampler(tr, k=k, shrink=shrink, tail_cap=tail_cap, aux=aux)
            for r in ridges:
                base.ridge = float(r)
                ll = heldout_loglik(base, te, hs, seed=seed)
                rows.append(ll.assign(k=k, ridge=r, fold=j))
    long = pd.concat(rows, ignore_index=True)
    long["sum"] = long["ll"] * long["n"]
    g = long.groupby(["k", "ridge", "h"])
    table = pd.DataFrame({"ll": g["sum"].sum() / g["n"].sum(),
                          "ll_se": g["ll"].std() / np.sqrt(g["ll"].count())}).reset_index()
    b = table.loc[table["ll"].idxmax()]
    return {"k": int(b["k"]), "ridge": float(b["ridge"]), "h": float(b["h"]), "ll": float(b["ll"])}, table
