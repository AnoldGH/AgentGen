"""W6: steer the generator toward a target workload by reweighting the donor population.

    t = Target([Quantile("duration_s", 0.5, value=1800),        # median session lasts 30 min
                Share("compactions > 0", factor=2.0),           # twice as many sessions compact
                Mixture("provider", {0: 0.5, 1: 0.5})])         # provider mix 50/50
    w, diag = solve_weights(train_features, t)                   # raises TargetError when refused
    sessions = generate_sessions(model, n, weights=w)            # or generate_sessions(model, n, target=t)
    sessions = generate_sessions(model, n, cond="calls > 50")    # n sessions from a bucket

A session's inside is causal (a call cannot start before the previous response; prompts grow call
by call), so a target is never reached by rescaling values inside a session. It is reached by
changing WHICH training sessions the smoothed bootstrap (``sampler.py``) draws as donors: this
module turns a target into one sampling weight per training row.

Target specification
--------------------
A ``Target`` is a list of constraints on the reweighted donor population. Every constraint is
LINEAR in the weights, sum_i w_i a_i = 0, which is what makes several at once a single problem:

``Mean(feature, value= | factor=, scale="log" | "linear")``
    Moment target. ``scale="log"`` (default) constrains the mean of log(x + c), i.e. the geometric
    mean, which is the natural location for the heavy-tailed features (c = 0 when the feature is
    strictly positive on the data, else 0.01 for seconds and 1 otherwise). ``scale="linear"``
    constrains the arithmetic mean; on calls or duration that mean is carried by a handful of
    sessions and a linear target collapses the weights onto them (TARGET_NOTES.md).
``Quantile(feature, q, value= | factor=)``
    P(x <= value) = q: "the median duration is 30 min" is ``Quantile("duration_s", 0.5, 1800)``.
``Shift(feature, factor, qs=deciles)``
    Distribution target: every listed quantile is multiplied by ``factor`` (one Quantile
    constraint per q), so the whole distribution moves and keeps its shape on a log scale.
``Share(where, value= | factor=, among=None)``
    Share of sessions inside a bucket (optionally among the sessions of another bucket):
    ``Share("compactions > 0", 0.2)``, ``Share("calls > 50", factor=2)``, ``Share("has_fanout", 0.3)``.
``Mixture(feature, shares, edges=None)``
    Mixture / histogram target. Categorical: ``Mixture("provider", {0: 0.3, 1: 0.7})``.
    Bucketed: ``Mixture("duration_s", [0.2, 0.5, 0.3], edges=[0, 60, 3600, inf])`` (bins
    [e_k, e_k+1)). Shares that sum to 1 give the categories that are not listed a share of 0.

``factor=`` states a target relative to the statistic of the (base-weighted) training rows.
A feature that is NaN for a session is "not defined" there (phi NaN policy): every statistic is
taken AMONG THE SESSIONS WHERE THE FEATURE IS DEFINED, and the share of such sessions is left to
move freely (it moves only as far as the minimum-divergence solution requires). Buckets
(``Bucket``; ``where=`` accepts a string, a dict, a boolean mask or a callable) are conjunctions
of comparisons on any column of the feature frame, including label columns such as a
workload-type label, and on the derived columns in ``DERIVED`` (``has_fanout``, ``compacted``,
``single_call``, ``duration_min``, ``calls_per_turn``). A NaN never satisfies a comparison.
``Target.from_spec`` builds the same objects from plain dicts (JSON/YAML).

Solver: exponential tilting (= entropy balancing)
-------------------------------------------------
``solve_weights`` returns the weights closest to the base weights b (uniform by default) in
Kullback-Leibler divergence, min_w sum_i w_i log(w_i / b_i), subject to the constraints and
sum w = 1. The solution is w_i proportional to b_i exp(lambda . a_i); lambda minimizes the smooth
convex dual log sum_i b_i exp(lambda . a_i), of dimension = number of constraints, by damped
Newton steps in plain numpy. Reasons for this choice over the alternatives named in the plan:

* Raking (iterative proportional fitting) handles only partitions (mixture targets). On those
  it converges to this same minimum-KL solution, so nothing is lost; moments and quantiles are
  out of its reach. Exponential tilting covers (a) to (d) in one solve.
* Minimum KL changes nothing it is not asked to change: inside a cell of a mixture target the
  relative weights stay as they were, and a moment target tilts along that feature only (for a
  log-scale mean, w proportional to x^lambda). Whatever else moves does so through the data's
  own correlation.
* Weights stay positive and proportional to the base, so targets and buckets compose (a bucket
  is a base with zeros), and the dual has a finite minimum exactly when the target lies strictly
  inside the convex hull of the data: infeasibility is detected, not papered over. Quadratic
  (chi-square / GREG) calibration is cheaper but returns negative weights when pushed.
* A share of exactly 0 or 1 is a hard restriction (zero weights) and is applied to the base
  before the solve. Conditioning on a bucket (``bucket_weights``) is this special case alone.

Refusals (``TargetError``; ``solve_weights(..., on_refuse="return")`` returns ``(None, diag)``)
  "outside_support"  a single constraint cannot be met by any weights on these rows (the value
                     is outside the data range, the bucket is empty, an unknown column...);
  "infeasible"       the constraints cannot hold together on these rows;
  "ess_collapse"     the solution exists but its effective sample size 1 / sum w^2 is below
                     ``min_ess`` (default ``default_min_ess(n)`` = max(50, 2% of the rows); see
                     TARGET_NOTES.md for the choice). The diagnostics then carry the furthest point toward the target
                     that keeps the ESS (``reachable``).
Diagnostics: status, n, n_support, ess, ess_frac, max_weight (largest normalized weight),
max_weight_ratio (= max_weight * n), top1pct_share, kl, per-constraint rows (target, achieved,
base value, error, met to ``tol``), lambda, iterations.

What the weights are solved on (calibration)
--------------------------------------------
By default the constraints hold on the weighted TRAINING ROWS. The generator then perturbs each
drawn donor (smoothed bootstrap) and realises it as calls, so the statistic of the generated
sessions drifts from the one solved for: a step in the weights at a quantile is blurred, and any
bias of the call model on that feature is added (measured in TARGET_NOTES.md). With
``solve_weights(..., pilot=rows)`` the same exponential tilt is solved so that the constraints
hold on realised rows instead: ``generate.pilot(model, "rows")`` (sampled feature rows) or
``generate.pilot(model, "sessions")`` (features recomputed from generated sessions);
``generate_sessions(..., target=t, calibrate="sessions")`` does both steps.

A bucket defined on a perturbed feature leaks at its edges for the same reason;
``sample_in_bucket`` (``generate_sessions(cond=..., cond_mode="reject")``) redraws the sampled
rows that left the bucket.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MIN_ESS_ABS = 50.0          # a target is refused when its effective sample size is below
MIN_ESS_FRAC = 0.02         # max(MIN_ESS_ABS, MIN_ESS_FRAC * n training rows); see TARGET_NOTES.md
DEFAULT_TOL = 1e-6          # constraint residual, on the constraint's own scale (log-mean or probability)
DECILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

DERIVED = {
    "has_fanout": lambda f: _col_or_nan(f, "children") > 0,
    "compacted": lambda f: _col_or_nan(f, "compactions") > 0,
    "single_call": lambda f: _col_or_nan(f, "calls") == 1,
    "duration_min": lambda f: _col_or_nan(f, "duration_s") / 60.0,
    "calls_per_turn": lambda f: _col_or_nan(f, "calls") / _col_or_nan(f, "turns"),
}
_NANFLAG = {"has_fanout": "children", "compacted": "compactions", "single_call": "calls"}


def default_min_ess(n: int) -> float:
    return max(MIN_ESS_ABS, MIN_ESS_FRAC * n)


class TargetError(ValueError):
    """A target or bucket that was refused. ``diagnostics`` holds the reason and the numbers."""

    def __init__(self, message: str, diagnostics: dict | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


# ------------------------------------------------------------------------------ columns
def _col_or_nan(f: pd.DataFrame, name: str) -> np.ndarray:
    if name not in f:
        raise TargetError(f"unknown column {name!r}: the feature frame has {list(f.columns)}",
                          {"status": "outside_support", "reason": f"unknown column {name!r}"})
    return pd.to_numeric(f[name], errors="coerce").to_numpy(float)


def column(f: pd.DataFrame, name: str) -> np.ndarray:
    """A column of the feature frame or a derived column. Numeric columns come back as float
    (NaN = not defined); label columns as an object array (None/NaN = not defined)."""
    if name in f:
        v = f[name]
        if pd.api.types.is_bool_dtype(v) or pd.api.types.is_numeric_dtype(v):
            return v.to_numpy(float)
        return v.to_numpy(object)
    if name in DERIVED:
        out = np.asarray(DERIVED[name](f), dtype=float)
        if name in _NANFLAG:                                   # an indicator of a NaN feature is NaN, not False
            out[np.isnan(_col_or_nan(f, _NANFLAG[name]))] = np.nan
        return out
    raise TargetError(f"unknown column {name!r}: not in the feature frame and not one of {sorted(DERIVED)}",
                      {"status": "outside_support", "reason": f"unknown column {name!r}"})


def _defined(v: np.ndarray) -> np.ndarray:
    if v.dtype == object:
        return np.array([x is not None and x == x for x in v], dtype=bool)
    return ~np.isnan(v)


# ------------------------------------------------------------------------------ buckets
_OPS = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal,
        "==": np.equal, "!=": np.not_equal}
_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
_TOK = re.compile(r"\s*(<=|>=|==|!=|<|>)\s*")


def _value(s: str):
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        return s[1:-1]
    low = s.lower()
    if low in ("true", "false"):
        return float(low == "true")
    try:
        return float(s)
    except ValueError:
        return s


@dataclass(frozen=True)
class Bucket:
    """A conjunction of comparisons ``(column, op, value)`` on the feature frame.

    ``Bucket.of(x)`` accepts a Bucket; a string such as ``"calls > 50 & provider == 1"``,
    ``"600 <= duration_s < 3600"``, ``"has_fanout"``, ``"workload_type == debug"``; or a dict
    ``{"duration_s": (600, 3600), "provider": 1, "workload_type": {"debug", "refactor"}}`` where
    a pair is the half-open range [lo, hi) (None = open end), a set is membership and a scalar
    is equality. A row whose column is NaN/None is never in the bucket.
    """
    conds: tuple
    label: str = ""

    @staticmethod
    def of(x) -> "Bucket":
        if isinstance(x, Bucket):
            return x
        if isinstance(x, str):
            return Bucket.parse(x)
        if isinstance(x, dict):
            conds = []
            for k, v in x.items():
                if isinstance(v, (set, frozenset)):
                    conds.append((k, "in", tuple(sorted(v, key=str))))
                elif isinstance(v, (tuple, list)):
                    if len(v) != 2:
                        raise TargetError(f"bucket range for {k!r} must be (lo, hi), got {v!r}")
                    if v[0] is not None:
                        conds.append((k, ">=", float(v[0])))
                    if v[1] is not None:
                        conds.append((k, "<", float(v[1])))
                elif isinstance(v, (bool, np.bool_)):
                    conds.append((k, "==", float(v)))
                else:
                    conds.append((k, "==", v))
            return Bucket(tuple(conds), " & ".join(_cond_str(c) for c in conds))
        raise TargetError(f"cannot read a bucket from {type(x).__name__}")

    @staticmethod
    def parse(expr: str) -> "Bucket":
        conds = []
        for part in re.split(r"\s*(?:&|\band\b)\s*", expr.strip()):
            if not part:
                raise TargetError(f"empty condition in bucket {expr!r}")
            tok = _TOK.split(part)
            if len(tok) == 1:                                   # bare flag: "has_fanout", "!compacted"
                neg = tok[0].startswith(("!", "~", "not "))
                name = re.sub(r"^(!|~|not\s+)", "", tok[0]).strip()
                conds.append((name, "==", 0.0 if neg else 1.0))
            elif len(tok) == 3:
                a, op, b = tok[0].strip(), tok[1], tok[2].strip()
                if isinstance(_value(a), float) and not isinstance(_value(b), float):
                    a, op, b = b, _FLIP[op], a                  # "50 < calls"
                conds.append((a, op, _value(b)))
            elif len(tok) == 5:                                 # "600 <= duration_s < 3600"
                lo, op1, name, op2, hi = (t.strip() for t in tok)
                conds.append((name, _FLIP[op1], _value(lo)))
                conds.append((name, op2, _value(hi)))
            else:
                raise TargetError(f"cannot parse bucket condition {part!r}")
        return Bucket(tuple(conds), expr.strip())

    @property
    def columns(self) -> list:
        return list(dict.fromkeys(c[0] for c in self.conds))

    def mask(self, f: pd.DataFrame) -> np.ndarray:
        m = np.ones(len(f), dtype=bool)
        for name, op, val in self.conds:
            v = column(f, name)
            ok = _defined(v)
            if op == "in":
                hit = np.array([x in val for x in v], dtype=bool) if v.dtype == object else np.isin(v, np.asarray(val, float))
            elif v.dtype == object:
                if op not in ("==", "!="):
                    raise TargetError(f"label column {name!r} supports ==, != and membership only")
                hit = np.array([str(x) == str(val) for x in v], dtype=bool)
                hit = hit if op == "==" else ~hit
            else:
                if not isinstance(val, (int, float, np.integer, np.floating)):
                    raise TargetError(f"column {name!r} is numeric; cannot compare it with {val!r}")
                with np.errstate(invalid="ignore"):
                    hit = _OPS[op](v, float(val))
            m &= ok & hit
        return m

    def __str__(self) -> str:
        return self.label or " & ".join(_cond_str(c) for c in self.conds)


def _cond_str(c) -> str:
    name, op, val = c
    if op == "in":
        return f"{name} in {{{', '.join(map(str, val))}}}"
    return f"{name} {op} {val:g}" if isinstance(val, float) else f"{name} {op} {val}"


def _where(where, f: pd.DataFrame) -> tuple:
    """(mask, label) from a bucket spec, a boolean array or a callable."""
    if callable(where) and not isinstance(where, Bucket):
        m = np.asarray(where(f), dtype=bool)
        return m, getattr(where, "__name__", "callable")
    if isinstance(where, (np.ndarray, pd.Series, list)) and not isinstance(where, str):
        m = np.asarray(where, dtype=bool)
        if m.shape != (len(f),):
            raise TargetError("a boolean mask must have one entry per training row")
        return m, "mask"
    b = Bucket.of(where)
    return b.mask(f), str(b)


# ------------------------------------------------------------------- weighted statistics
def _norm(w, n: int | None = None) -> np.ndarray:
    if w is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(w, dtype=float)
    return w / w.sum()


def weighted_quantile(x, q, w=None) -> float:
    """Quantile of the weighted sample (midpoint rule, linear interpolation). NaN dropped."""
    x = np.asarray(x, dtype=float)
    w = np.ones(len(x)) if w is None else np.asarray(w, dtype=float)
    ok = ~np.isnan(x) & (w > 0)
    x, w = x[ok], w[ok]
    if len(x) == 0:
        return float("nan")
    o = np.argsort(x, kind="mergesort")
    x, w = x[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, x))


def weighted_mean(x, w=None) -> float:
    x = np.asarray(x, dtype=float)
    w = np.ones(len(x)) if w is None else np.asarray(w, dtype=float)
    ok = ~np.isnan(x)
    return float((x[ok] * w[ok]).sum() / w[ok].sum()) if w[ok].sum() > 0 else float("nan")


def weighted_w1(x, y, wx=None, wy=None) -> float:
    """1-Wasserstein distance between two weighted samples (area between the two CDFs). NaN dropped."""
    def clean(v, w):
        v = np.asarray(v, dtype=float)
        w = np.ones(len(v)) if w is None else np.asarray(w, dtype=float)
        ok = ~np.isnan(v) & (w > 0)
        return v[ok], w[ok] / w[ok].sum() if ok.any() else w[ok]
    x, wx = clean(x, wx)
    y, wy = clean(y, wy)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    pts = np.concatenate([x, y])
    o = np.argsort(pts, kind="mergesort")
    pts = pts[o]
    d = np.concatenate([wx, -wy])[o]
    return float(np.abs(np.cumsum(d)[:-1]) @ np.diff(pts))


def ess(w) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=float)
    s = w.sum()
    return float(s * s / (w * w).sum()) if s > 0 else 0.0


def expected_duplicate_share(w, n: int) -> float:
    """Expected share of ``n`` weighted draws whose donor was already drawn: 1 - E[distinct] / n."""
    p = _norm(w)
    distinct = -np.expm1(n * np.log1p(-np.minimum(p, 1 - 1e-15))).sum()
    return float(1.0 - distinct / n) if n > 0 else 0.0


# --------------------------------------------------------------------------- constraints
@dataclass
class _Atom:
    """One linear constraint: sum_i w_i d_i (g_i - t) = 0, i.e. E_w[g | d] = t."""
    label: str
    g: np.ndarray               # value per row (ignored where not d)
    d: np.ndarray               # rows where the statistic is defined
    t: float                    # target on the g scale
    kind: str                   # "mean" | "prob"
    show: object                # callable(w) -> the statistic in natural units
    target_show: float
    stat: str                   # human name of the natural-unit statistic
    resolved: object = None     # the same constraint with explicit values (no factor=), for ``tilt_weights``


def _log_offset(feature: str, x: np.ndarray) -> float:
    if np.nanmin(x) > 0:
        return 0.0
    return 0.01 if feature.endswith("_s") else 1.0


def _resolve(value, factor, base_stat: float, what: str) -> float:
    if (value is None) == (factor is None):
        raise TargetError(f"{what}: give exactly one of value= and factor=")
    return float(value) if value is not None else float(factor) * base_stat


@dataclass(frozen=True)
class Mean:
    feature: str
    value: float | None = None
    factor: float | None = None
    scale: str = "log"
    offset: float | None = None     # c of log(x + c); None = automatic (module docstring)

    def atoms(self, f, b):
        x = column(f, self.feature).astype(float)
        d = ~np.isnan(x)
        if not (d & (b > 0)).any():
            raise _unsupported(f"{self.feature} is not defined on any row with positive base weight")
        if self.scale == "log":
            c = _log_offset(self.feature, x[d]) if self.offset is None else float(self.offset)
            g = np.log(np.where(d, x, 1.0) + c)
            def show(w, g=g, d=d, c=c):
                return math.exp(weighted_mean(np.where(d, g, np.nan), w)) - c
            v = _resolve(self.value, self.factor, show(b), f"Mean({self.feature})")
            if v + c <= 0:
                raise _unsupported(f"geometric mean of {self.feature} must be positive, got {v:g}")
            return [_Atom(f"gmean({self.feature})", g, d, math.log(v + c), "mean", show, v, "geometric mean",
                          Mean(self.feature, value=v, scale="log", offset=c))]
        if self.scale != "linear":
            raise TargetError(f"Mean scale must be 'log' or 'linear', got {self.scale!r}")
        g = np.where(d, x, 0.0)
        def show(w, x=x):
            return weighted_mean(x, w)
        v = _resolve(self.value, self.factor, show(b), f"Mean({self.feature})")
        return [_Atom(f"mean({self.feature})", g, d, v, "mean", show, v, "mean", Mean(self.feature, value=v, scale="linear"))]


@dataclass(frozen=True)
class Quantile:
    feature: str
    q: float
    value: float | None = None
    factor: float | None = None

    def atoms(self, f, b):
        if not 0 < self.q < 1:
            raise TargetError(f"Quantile q must be in (0, 1), got {self.q}")
        x = column(f, self.feature).astype(float)
        d = ~np.isnan(x)
        if not (d & (b > 0)).any():
            raise _unsupported(f"{self.feature} is not defined on any row with positive base weight")
        def show(w, x=x, q=self.q):
            return weighted_quantile(x, q, w)
        v = _resolve(self.value, self.factor, show(b), f"Quantile({self.feature}, {self.q:g})")
        with np.errstate(invalid="ignore"):
            g = (x <= v).astype(float)
        name = "median" if self.q == 0.5 else f"q{self.q:g}"
        return [_Atom(f"{name}({self.feature})", g, d, float(self.q), "prob", show, v, name,
                      Quantile(self.feature, self.q, value=v))]


@dataclass(frozen=True)
class Shift:
    feature: str
    factor: float
    qs: tuple = DECILES

    def atoms(self, f, b):
        out = []
        for q in self.qs:
            out += Quantile(self.feature, float(q), factor=self.factor).atoms(f, b)
        return out


@dataclass(frozen=True)
class Share:
    where: object
    value: float | None = None
    factor: float | None = None
    among: object = None

    def atoms(self, f, b):
        m, label = _where(self.where, f)
        if self.among is None:
            d, alabel = np.ones(len(f), bool), ""
        else:
            d, alabel = _where(self.among, f)
        if not (d & (b > 0)).any():
            raise _unsupported(f"no row with positive base weight in {alabel or 'the population'}")
        g = m.astype(float)
        def show(w, g=g, d=d):
            return weighted_mean(np.where(d, g, np.nan), w)
        name = f"share({label}" + (f" | {alabel})" if alabel else ")")
        v = _resolve(self.value, self.factor, show(b), name)
        if not 0 <= v <= 1:
            raise _unsupported(f"{name} = {v:g} is not a share (the base share is {show(b):.4g})")
        return [_Atom(name, g, d, v, "prob", show, v, "share", Share(self.where, value=v, among=self.among))]


@dataclass(frozen=True)
class Mixture:
    feature: str
    shares: object                  # {category: share} or, with edges, a sequence of bin shares
    edges: tuple | None = None

    def atoms(self, f, b):
        v = column(f, self.feature)
        d = _defined(v)
        if not (d & (b > 0)).any():
            raise _unsupported(f"{self.feature} is not defined on any row with positive base weight")
        cells = []
        if self.edges is not None:
            e = [float(x) for x in self.edges]
            sh = list(self.shares.values()) if isinstance(self.shares, dict) else list(self.shares)
            if len(sh) != len(e) - 1 or any(a >= c for a, c in zip(e, e[1:])):
                raise TargetError(f"Mixture({self.feature}): need increasing edges and one share per bin")
            x = v.astype(float)
            with np.errstate(invalid="ignore"):
                for lo, hi, s in zip(e, e[1:], sh):
                    cells.append((f"{lo:g} <= {self.feature} < {hi:g}", d & (x >= lo) & (x < hi), s))
        else:
            if not isinstance(self.shares, dict):
                raise TargetError(f"Mixture({self.feature}): shares must be a dict without edges")
            for cat, s in self.shares.items():
                if v.dtype == object:
                    m = np.array([str(x) == str(cat) for x in v], dtype=bool) & d
                else:
                    m = d & (v == float(cat))
                cells.append((f"{self.feature} == {cat}", m, s))
        total = float(sum(s for _, _, s in cells))
        if any(s is None or s < 0 for _, _, s in cells) or total > 1 + 1e-9:
            raise TargetError(f"Mixture({self.feature}): shares must be >= 0 and sum to at most 1 (sum {total:g})")
        if abs(total - 1) <= 1e-9:
            rest = d & ~np.any([m for _, m, _ in cells], axis=0)
            if rest.any():
                cells.append((f"{self.feature} in none of the listed cells", rest, 0.0))
        out = []
        for label, m, s in cells:
            g = m.astype(float)
            def show(w, g=g, d=d):
                return weighted_mean(np.where(d, g, np.nan), w)
            out.append(_Atom(f"share({label})", g, d, float(s), "prob", show, float(s), "share", self))
        return out


_KINDS = {"mean": Mean, "quantile": Quantile, "shift": Shift, "share": Share, "mixture": Mixture}


@dataclass
class Target:
    """Constraints to hold at once on the reweighted donor population (module docstring)."""
    constraints: list = field(default_factory=list)
    name: str = ""

    def __post_init__(self):
        if not isinstance(self.constraints, (list, tuple)):
            self.constraints = [self.constraints]
        self.constraints = list(self.constraints)

    @staticmethod
    def from_spec(spec, name: str = "") -> "Target":
        """Build from plain data: a list of dicts ``{"kind": "quantile", "feature": "duration_s",
        "q": 0.5, "value": 1800}`` (kinds: mean, quantile, shift, share, mixture; the other keys
        are the constructor arguments), or ``{"name": ..., "constraints": [...]}``."""
        if isinstance(spec, dict):
            name = spec.get("name", name)
            spec = spec["constraints"]
        cons = []
        for item in spec:
            kw = dict(item)
            kind = kw.pop("kind", None)
            if kind not in _KINDS:
                raise TargetError(f"unknown constraint kind {kind!r}; known: {sorted(_KINDS)}")
            if "edges" in kw and kw["edges"] is not None:
                kw["edges"] = tuple(kw["edges"])
            if "qs" in kw:
                kw["qs"] = tuple(kw["qs"])
            if kind == "mixture" and isinstance(kw.get("shares"), dict):
                kw["shares"] = {_value(k) if isinstance(k, str) else k: v for k, v in kw["shares"].items()}
            cons.append(_KINDS[kind](**kw))
        return Target(cons, name)

    def describe(self) -> str:
        return self.name or "; ".join(repr(c) for c in self.constraints)


def _unsupported(msg: str) -> TargetError:
    return TargetError("target outside the support of the data: " + msg, {"status": "outside_support", "reason": msg})


# --------------------------------------------------------------------------------- solver
def _tilt(A: np.ndarray, logb: np.ndarray, lam0=None, max_iter: int = 200, gtol: float = 1e-10):
    """min_lam log sum_i b_i exp(A_i . lam) by damped Newton. Returns (w, lam, iterations, max |grad|)."""
    m = A.shape[1]
    lam = np.zeros(m) if lam0 is None else np.array(lam0, dtype=float)

    def state(lam):
        s = A @ lam + logb
        mx = s.max()
        e = np.exp(s - mx)
        z = e.sum()
        return mx + math.log(z), e / z

    F, w = state(lam)
    g = w @ A
    it = 0
    for it in range(1, max_iter + 1):
        if np.abs(g).max() < gtol:
            break
        Aw = A * w[:, None]
        H = A.T @ Aw - np.outer(g, g)
        step = -np.linalg.lstsq(H + 1e-12 * np.eye(m), g, rcond=1e-12)[0]
        if not np.isfinite(step).all() or g @ step >= 0:
            step = -g
        a = 1.0
        while True:
            F2, w2 = state(lam + a * step)
            if np.isfinite(F2) and F2 <= F + 1e-4 * a * (g @ step):
                break
            a *= 0.5
            if a < 1e-12:
                return w, lam, it, float(np.abs(g).max())
        lam, F, w = lam + a * step, F2, w2
        g = w @ A
    return w, lam, it, float(np.abs(g).max())


def _calibrate(A: np.ndarray, R: np.ndarray, Dn: np.ndarray, logb: np.ndarray, lam0: np.ndarray, stop: float,
               max_iter: int = 200):
    """Least-squares root of F_j(lam) = sum_i w_i R_ij / sum_i w_i Dn_ij, w_i proportional to
    b_i exp(A_i . lam): the tilt runs along the donors' own constraint functions (A), the
    constraints are read on what the donors turn into (R, Dn: per-donor pilot averages).
    Levenberg-Marquardt from ``lam0``, stopping once max |F| < ``stop``.
    Returns (w, lam, iterations, max |F|)."""
    lam, mu = np.array(lam0, dtype=float), 1e-3

    def state(lam):
        s = A @ lam + logb
        e = np.exp(s - s.max())
        w = e / e.sum()
        N, D = w @ R, np.maximum(w @ Dn, 1e-300)
        return w, N / D, N, D

    w, F, N, D = state(lam)
    it = 0
    for it in range(1, max_iter + 1):
        if np.abs(F).max() < stop:
            break
        Aw, Abar = A * w[:, None], w @ A
        J = (R.T @ Aw - np.outer(N, Abar)) / D[:, None] - (N / D ** 2)[:, None] * (Dn.T @ Aw - np.outer(D, Abar))
        JJ, g = J.T @ J, J.T @ F
        while True:
            step = -np.linalg.lstsq(JJ + mu * np.diag(np.diag(JJ)) + 1e-15 * np.eye(len(g)), g, rcond=None)[0]
            w2, F2, N2, D2 = state(lam + step)
            if np.isfinite(F2).all() and F2 @ F2 < F @ F:
                mu = max(mu / 3.0, 1e-9)
                break
            mu *= 4.0
            if mu > 1e9:
                return w, lam, it, float(np.abs(F).max())
        lam, w, F, N, D = lam + step, w2, F2, N2, D2
    return w, lam, it, float(np.abs(F).max())


def _base(f: pd.DataFrame, base) -> np.ndarray:
    n = len(f)
    if n == 0:
        raise TargetError("no training rows", {"status": "outside_support", "reason": "no training rows"})
    if base is None:
        return np.full(n, 1.0 / n)
    b = np.asarray(base, dtype=float)
    if b.shape != (n,) or (b < 0).any() or not np.isfinite(b).all() or b.sum() <= 0:
        raise TargetError("base weights: one finite non-negative weight per training row, not all zero")
    return b / b.sum()


def _weight_stats(w: np.ndarray, n: int) -> dict:
    e = ess(w)
    k = max(1, int(math.ceil(0.01 * n)))
    return {"ess": e, "ess_frac": e / n, "n_support": int((w > 0).sum()), "max_weight": float(w.max()),
            "max_weight_ratio": float(w.max() * n), "top1pct_share": float(np.sort(w)[::-1][:k].sum())}


def _labelled(atoms: list) -> list:
    """Make atom labels unique (they are the keys of diag["lambda"])."""
    seen: dict = {}
    for a in atoms:
        seen[a.label] = seen.get(a.label, 0) + 1
        if seen[a.label] > 1:
            a.label = f"{a.label} #{seen[a.label]}"
    return atoms


def _pilot_terms(f: pd.DataFrame, pilot: pd.DataFrame, resolved: "Target", n: int) -> tuple:
    """Per-donor averages of the constraint functions over the donor's realised (pilot) rows:
    {label: (mean d'g', mean d', show(w))}, the donors that have pilot rows, and the pilot frame."""
    if "donor" not in pilot:
        raise TargetError("pilot rows need a 'donor' column (positional index of the training row)")
    pf = pilot.reset_index(drop=True).copy()
    don = pf["donor"].to_numpy(np.int64)
    if len(don) == 0 or don.min() < 0 or don.max() >= n:
        raise TargetError("pilot 'donor' must index the training rows")
    for c in f.columns:                                        # label / extra columns: inherited from the donor
        if c not in pf:
            pf[c] = f[c].to_numpy()[don]
    cnt = np.bincount(don, minlength=n).astype(float)
    per_row = 1.0 / cnt[don]
    terms = {}
    for a in _labelled([a for c in resolved.constraints for a in c.atoms(pf, np.full(len(pf), 1.0 / len(pf)))]):
        sg = np.bincount(don, weights=np.where(a.d, a.g, 0.0), minlength=n) / np.maximum(cnt, 1)
        dn = np.bincount(don, weights=a.d.astype(float), minlength=n) / np.maximum(cnt, 1)
        terms[a.label] = (sg, dn, (lambda w, a=a: a.show(np.asarray(w)[don] * per_row)))
    return terms, cnt > 0


def solve_weights(train_features: pd.DataFrame, target, base=None, min_ess: float | None = None,
                  tol: float = DEFAULT_TOL, on_refuse: str = "raise", pilot: pd.DataFrame | None = None,
                  _reach: bool = True) -> tuple:
    """Minimum-KL donor weights meeting ``target`` -> ``(weights, diagnostics)``.

    ``train_features``: one row per training session, in the order the sampler was fitted on
    (``phi.session_features``; extra label columns are welcome). ``target``: a ``Target``, one
    constraint, a list of constraints, or a spec for ``Target.from_spec``. ``base``: starting
    weights (default uniform), e.g. the output of ``bucket_weights``. ``min_ess``: refuse when
    the effective sample size falls below it (default ``default_min_ess(n)``; 0 disables).
    The weights sum to 1. Refusals raise ``TargetError`` (``on_refuse="return"``: weights None).

    ``pilot`` (calibration): a frame of REALISED rows, each with the positional index of its
    training row in ``donor``: rows sampled by the smoothed bootstrap, or features recomputed
    from generated sessions (``generate.pilot``). The weights keep the same form, an exponential
    tilt along the DONORS' own constraint functions, w_i proportional to b_i exp(lambda . a_i), but
    lambda is now chosen so that the constraints hold on what the donors turn into (each
    donor's pilot rows, weighted by the donor's weight) instead of on the donors themselves
    (Levenberg-Marquardt on the constraint residuals, started at the plain solution).
    A pilot statistic is known only to its Monte-Carlo error, so the tolerance is raised to
    max(``tol``, 2 / sqrt(pilot rows)) (about 4 standard errors of a share near 0.5) and the
    iteration stops once it is inside a quarter of that, which keeps the weights as close to
    the plain solution as the pilot can tell apart.
    The blur of the bootstrap or a bias of the call model on the targeted statistic is thus
    absorbed by the weights. Because the weights depend on the donor's own values only, they
    are independent of the pilot noise (tilting along per-donor pilot averages instead overfits
    that noise and does not hold on fresh draws: TARGET_NOTES.md). Values given as ``factor=``
    stay relative to the real training rows. Each constraint row reports ``achieved`` on the
    pilot population and ``achieved_rows`` on the training rows.
    """
    if on_refuse not in ("raise", "return"):
        raise ValueError(on_refuse)
    f = train_features.reset_index(drop=True)
    n = len(f)
    min_ess = default_min_ess(n) if min_ess is None else float(min_ess)
    target = _as_target(target)
    diag = {"status": "ok", "reason": "", "target": target.describe(), "n": n, "min_ess": min_ess, "tol": tol,
            "calibrated": pilot is not None, "constraints": [], "warnings": [], "iterations": 0, "lambda": {}}

    def refuse(status, reason):
        diag.update(status=status, reason=reason)
        if on_refuse == "raise":
            raise TargetError(f"target refused ({status}): {reason}", diag)
        return None, diag

    try:
        b0 = _base(f, base)
        atoms = _labelled([a for c in target.constraints for a in c.atoms(f, b0)])
        res = []
        for a in atoms:
            if not any(a.resolved is r for r in res):
                res.append(a.resolved)
        diag["resolved"] = Target(res, target.describe())
        terms, covered = ({}, None) if pilot is None else _pilot_terms(f, pilot, diag["resolved"], n)
    except TargetError as e:
        if e.diagnostics.get("status") != "outside_support":
            raise
        return refuse("outside_support", e.diagnostics.get("reason", str(e)))
    diag["base_ess"] = ess(b0)
    if pilot is not None:                                      # a pilot statistic is only known to its Monte-Carlo error
        tol = max(tol, 2.0 / math.sqrt(len(pilot)))
        diag["tol"] = tol

    # hard restrictions: shares of exactly 0 or 1 (always on the donor rows themselves)
    b = b0.copy()
    soft = []
    for a in atoms:
        if a.kind == "prob" and a.t <= 0:
            b[a.d & (a.g > 0.5)] = 0.0
        elif a.kind == "prob" and a.t >= 1:
            b[a.d & (a.g < 0.5)] = 0.0
        else:
            soft.append(a)
    if b.sum() <= 0:
        return refuse("outside_support", "no training row satisfies the hard restrictions (shares of 0 or 1)")
    b = b / b.sum()
    sup = b > 0
    if covered is not None and (sup & ~covered).any():
        diag["warnings"].append(f"{int((sup & ~covered).sum())} available training rows have no pilot row; "
                                "their own values are used for them")

    # constraint j: sum_i w_i (sg_ij - t_j dn_ij) = 0. Plain: sg = d g, dn = d of the donor row (sg0, dn0).
    # Calibrated: the same quantities averaged over the donor's pilot rows (sg, dn).
    sg0, dn0, sg, dn, show = {}, {}, {}, {}, {}
    for a in atoms:
        sg0[a.label], dn0[a.label], show[a.label] = np.where(a.d, a.g, 0.0), a.d.astype(float), a.show
        sg[a.label], dn[a.label] = sg0[a.label], dn0[a.label]
        if a.label in terms and a in soft:
            psg, pdn, pshow = terms[a.label]
            sg[a.label] = np.where(covered, psg, sg0[a.label])
            dn[a.label] = np.where(covered, pdn, dn0[a.label])
            show[a.label] = pshow
        elif pilot is not None and a in soft:
            return refuse("outside_support", f"{a.label} cannot be evaluated on the pilot rows")

    # per-constraint support
    for a in atoms:
        m = sup & a.d
        if not m.any():
            return refuse("outside_support", f"{a.label}: not defined on any row that remains available")
        lo, hi = float(a.g[m].min()), float(a.g[m].max())
        if a in soft:
            r = (sg[a.label] - a.t * dn[a.label])[sup]
            if not (r.min() < 0 < r.max()):
                if a.kind == "prob" and a.stat != "share":
                    return refuse("outside_support", f"{a.label} = {a.target_show:g} is {'below' if r.max() <= 0 else 'above'} "
                                                     "every available row of the data")
                if a.kind == "prob":
                    why = "no available row is inside the cell" if r.max() <= 0 else "every available row is inside the cell"
                    return refuse("outside_support", f"{a.label} = {a.target_show:g} cannot be reached: {why}")
                rng_ = (a.show(np.where(m & (a.g == lo), 1.0, 0.0)), a.show(np.where(m & (a.g == hi), 1.0, 0.0)))
                return refuse("outside_support", f"{a.label} = {a.target_show:g} is outside the data range "
                                                 f"[{rng_[0]:g}, {rng_[1]:g}]")
        elif (a.t >= 1 and lo < 0.5) or (a.t <= 0 and hi > 0.5):
            return refuse("infeasible", f"{a.label} = {a.t:g} contradicts another hard restriction")

    idx = np.flatnonzero(sup)
    logb = np.log(b[idx])

    def tilt(ts):
        """Weights for targets ``ts``: the convex plain solve, then (calibrated) the same tilt
        family re-solved so that the pilot statistics equal ``ts``."""
        A = np.column_stack([sg0[a.label][idx] - t * dn0[a.label][idx] for a, t in zip(soft, ts)])
        s = np.sqrt((b[idx, None] * A * A).sum(0))
        s = np.where(s > 0, s, 1.0)
        ws, lam, it, gmax = _tilt(A / s, logb)
        if pilot is not None:
            R = np.column_stack([sg[a.label][idx] - t * dn[a.label][idx] for a, t in zip(soft, ts)])
            Dn = np.column_stack([dn[a.label][idx] for a in soft])
            ws, lam, it2, gmax = _calibrate(A / s, R, Dn, logb, lam, 0.25 * tol)
            it += it2
        w = np.zeros(n)
        w[idx] = ws
        return w / w.sum(), lam / s, it, gmax

    w = b.copy()
    if soft:
        w, lam, it, _ = tilt([a.t for a in soft])
        diag.update(iterations=it, **{"lambda": {a.label: float(v) for a, v in zip(soft, lam)}})

    worst = None
    for a in atoms:
        den = float((w * dn[a.label]).sum())
        resid = float((w * (sg[a.label] - a.t * dn[a.label])).sum() / den) if den > 0 else float("nan")
        row = {"constraint": a.label, "stat": a.stat, "target": a.target_show, "achieved": show[a.label](w),
               "achieved_rows": a.show(w), "base": a.show(b0), "residual": resid, "met": bool(abs(resid) <= tol),
               "hard": a not in soft}
        diag["constraints"].append(row)
        if not row["met"] and (worst is None or abs(resid) > abs(worst["residual"]) or resid != resid):
            worst = row
        if row["met"] and a.stat not in ("share", "mean", "geometric mean") and a.target_show != 0 \
                and abs(row["achieved"] / a.target_show - 1) > 0.05:
            diag["warnings"].append(f"{a.label}: P(x <= {a.target_show:g}) = {a.t:g} holds, but the reweighted data have a "
                                    f"gap there and the quantile is not unique (interpolated value {row['achieved']:.4g})")
    diag.update(_weight_stats(w, n))
    with np.errstate(divide="ignore", invalid="ignore"):
        diag["kl"] = float(np.where(w > 0, w * np.log(w / np.where(b0 > 0, b0, 1.0)), 0.0).sum())
    if worst is not None:
        return refuse("infeasible", "the constraints cannot hold together on these rows: the solver stopped with "
                      f"{worst['constraint']} at {worst['achieved']:.6g} instead of {worst['target']:.6g} "
                      f"(residual {worst['residual']:.3g}, ESS {diag['ess']:.1f})")
    if diag["ess"] < min_ess:
        reason = (f"effective sample size {diag['ess']:.1f} is below min_ess = {min_ess:g} "
                  f"(n = {n}, largest weight {diag['max_weight']:.3g} = {diag['max_weight_ratio']:.0f}x uniform)")
        if _reach and soft and ess(b) >= min_ess:
            start = np.array([float((b * sg[a.label]).sum() / max((b * dn[a.label]).sum(), 1e-300)) for a in soft])
            end = np.array([a.t for a in soft])
            lo_, hi_, best = 0.0, 1.0, b
            for _ in range(18):                                # bisection on the way from the base statistics to the targets
                mid = 0.5 * (lo_ + hi_)
                wm, _, _, gmax = tilt(start + mid * (end - start))
                if gmax < max(1e-6, tol) and ess(wm) >= min_ess:
                    lo_, best = mid, wm
                else:
                    hi_ = mid
            diag["reachable"] = {"fraction": lo_, "ess": ess(best), "constraints": [
                {"constraint": a.label, "target": a.target_show, "achieved": show[a.label](best)} for a in soft]}
            reason += (f"; the furthest point toward the target that keeps it is {lo_:.0%} of the way: "
                       + ", ".join(f"{r['constraint']} = {r['achieved']:.4g}" for r in diag["reachable"]["constraints"]))
        elif ess(b) < min_ess:
            diag["reachable"] = {"fraction": 0.0, "ess": ess(b), "constraints": []}
            reason += f"; the hard restrictions alone leave only {int(sup.sum())} rows"
        return refuse("ess_collapse", reason)
    return w, diag


def _as_target(target) -> Target:
    if isinstance(target, Target):
        return target
    if isinstance(target, tuple(_KINDS.values())):
        return Target([target])
    if isinstance(target, dict) or (isinstance(target, (list, tuple)) and target and isinstance(target[0], dict)):
        return Target.from_spec(target)
    if isinstance(target, (list, tuple)):
        return Target(list(target))
    raise TargetError(f"cannot read a target from {type(target).__name__}")


def tilt_weights(features: pd.DataFrame, diag: dict, base=None) -> np.ndarray:
    """Apply a solved tilt to OTHER rows (e.g. held-out sessions): w_i proportional to
    b_i exp(sum_j lambda_j d_ij (g_ij - t_j)) with the lambda and the resolved targets stored in
    ``diag``, and zero where a hard restriction excludes the row. This is the population the
    target would select from those rows, which gives reweighted held-out references."""
    f = features.reset_index(drop=True)
    b = _base(f, base)
    lam = diag.get("lambda", {})
    atoms = _labelled([a for c in diag["resolved"].constraints for a in c.atoms(f, b)])
    s = np.zeros(len(f))
    for a in atoms:
        if a.kind == "prob" and a.t <= 0:
            b = np.where(a.d & (a.g > 0.5), 0.0, b)
        elif a.kind == "prob" and a.t >= 1:
            b = np.where(a.d & (a.g < 0.5), 0.0, b)
        elif a.label in lam:
            s += lam[a.label] * np.where(a.d, a.g - a.t, 0.0)
    w = b * np.exp(s - s[b > 0].max()) if (b > 0).any() else b
    return w / w.sum() if w.sum() > 0 else w


def measure(features: pd.DataFrame, diag: dict, weights=None) -> dict:
    """The targeted statistics, in natural units, on any feature frame (training rows with
    weights, sampled rows, features recomputed from generated sessions): {constraint: value}."""
    f = features.reset_index(drop=True)
    w = _base(f, weights)
    out = {}
    try:
        atoms = _labelled([a for c in diag["resolved"].constraints for a in c.atoms(f, w)])
    except TargetError:
        atoms = []
        for c in diag["resolved"].constraints:
            try:
                atoms += c.atoms(f, w)
            except TargetError:
                pass
        atoms = _labelled(atoms)
    for a in atoms:
        out[a.label] = a.show(w)
    return out


def bucket_label(bucket) -> str:
    if isinstance(bucket, str):
        return bucket
    return str(Bucket.of(bucket)) if isinstance(bucket, (dict, Bucket)) else "mask"


# --------------------------------------------------------------------------- conditioning
def bucket_weights(train_features: pd.DataFrame, bucket, base=None, min_ess: float | None = None,
                   on_refuse: str = "raise") -> tuple:
    """Donor weights for "sessions from bucket B": the special case ``Share(B, 1.0)`` of
    ``solve_weights`` (zero weight outside B, base weights unchanged inside)."""
    return solve_weights(train_features, Target([Share(bucket, 1.0)], name=f"cond: {bucket_label(bucket)}"), base=base,
                         min_ess=min_ess, on_refuse=on_refuse)


def resolve_weights(train_features: pd.DataFrame, target=None, cond=None, weights=None,
                    min_ess: float | None = None, pilot: pd.DataFrame | None = None) -> tuple:
    """Weights for ``generate_sessions``: ``weights`` (base) -> restricted to ``cond`` -> tilted to
    ``target``. Returns ``(weights or None, diagnostics or None)``; diagnostics are those of the
    last step, with the bucket step under ``"cond"``."""
    w, diag, cdiag = weights, None, None
    if cond is not None:
        w, cdiag = bucket_weights(train_features, cond, base=w, min_ess=min_ess)
        diag = cdiag
    if target is not None:
        w, diag = solve_weights(train_features, target, base=w, min_ess=min_ess, pilot=pilot)
        if cdiag is not None:
            diag["cond"] = cdiag
    return w, diag


def in_bucket(x: pd.DataFrame, bucket, train_features: pd.DataFrame | None = None) -> np.ndarray:
    """Bucket membership of sampled or generated feature rows. Columns the rows do not carry
    (label columns) are taken from the donor's training row when ``x`` has a ``donor`` column."""
    b = Bucket.of(bucket)
    need = [c for c in b.columns if c not in x and c not in DERIVED]
    if need:
        if train_features is None or "donor" not in x:
            raise TargetError(f"columns {need} are not in the rows and no donor rows were given")
        tf = train_features.reset_index(drop=True)
        x = x.copy()
        for c in need:
            x[c] = column(tf, c)[x["donor"].to_numpy()]
    return b.mask(x)


def sample_in_bucket(sampler, n: int, rng, bucket, train_features: pd.DataFrame, weights=None,
                     h: float | None = None, max_rounds: int = 50, **kw) -> tuple:
    """``n`` sampled feature rows that are INSIDE the bucket after perturbation.

    Donors are drawn with ``weights`` (give the output of ``bucket_weights``/``resolve_weights``);
    rows that the smoothed bootstrap moved out of the bucket are rejected and redrawn. Returns
    ``(rows, acceptance rate)``. Rejection keeps only in-bucket donors' mass, so near a bucket edge
    the density is that of the donors' kernels truncated at the edge (mass that out-of-bucket
    donors would have sent in is not added).
    """
    rng = np.random.default_rng(rng)
    parts, got, drawn = [], 0, 0
    for _ in range(max_rounds):
        m = max(64, int(1.3 * (n - got) / max(got / drawn if drawn and got else 0.7, 0.05)))
        x = sampler.sample(m, rng, weights=weights, h=h, **kw)
        keep = in_bucket(x, bucket, train_features)
        drawn += m
        got += int(keep.sum())
        parts.append(x[keep])
        if got >= n:
            break
    else:
        raise TargetError(f"bucket {bucket}: only {got} of {drawn} sampled rows stayed inside after {max_rounds} rounds",
                          {"status": "ess_collapse", "reason": "rejection sampling did not fill the request"})
    out = pd.concat(parts, ignore_index=True).iloc[:n].reset_index(drop=True)
    return out, got / drawn


def format_diagnostics(diag: dict) -> str:
    """Human-readable summary of ``solve_weights`` diagnostics."""
    lines = [f"target: {diag.get('target', '')}", f"status: {diag['status']}" + (f" ({diag['reason']})" if diag.get("reason") else "")]
    if "ess" in diag:
        lines.append(f"n = {diag['n']}, support = {diag['n_support']}, ESS = {diag['ess']:.1f} ({diag['ess_frac']:.1%}), "
                     f"max weight = {diag['max_weight']:.3g} ({diag['max_weight_ratio']:.1f}x uniform), "
                     f"top-1% rows hold {diag['top1pct_share']:.1%}, KL = {diag['kl']:.3f}, iterations = {diag['iterations']}")
    for r in diag.get("constraints", []):
        lines.append(f"  {'ok ' if r['met'] else 'NOT'} {r['constraint']}: target {r['target']:.6g}, achieved {r['achieved']:.6g}, "
                     f"base {r['base']:.6g}, residual {r['residual']:.2e}" + (" [hard]" if r["hard"] else ""))
    lines += [f"  warning: {x}" for x in diag.get("warnings", [])]
    return "\n".join(lines)
