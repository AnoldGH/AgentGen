"""W6 evaluation: does reweighting the donor population steer the generator, and how far?

    python -m experiments.sessions.target_check                    # all sections, about 60 min
    python -m experiments.sessions.target_check --quick            # smaller n, fewer seeds and sweep points
    python -m experiments.sessions.target_check --sections control,cond

Sections (tables are printed and written to ``out/w6_target/<section>*.csv``):
  control   the acceptance test: single-dimension targets and one combined target. For each, the
            targeted statistic on weighted real rows / sampled feature rows / generated sessions,
            and the move of every other feature against seed noise and against the move the
            data's own correlation predicts (the same weights applied to the real training rows).
  range     per-dimension sweep: effective sample size, largest weight, duplicate-donor share,
            target error on generated sessions, nearest-training-row distance against held-out
            sessions reweighted with the same tilt.
  tailcap   targets that move mass into the tail, with and without the sampler's tail cap.
  cond      conditioning by bucket: share of sampled / generated sessions inside the bucket.
  fanout    feature-level check of fan-out targets and buckets on Weka roots (sampled rows only:
            generate.py does not attach fan-out yet).

Setup: TraceLab, developer split 0 of the evaluation protocol; the generator is fitted on the
training developers; the held-out developers serve only as the novelty reference. All statistics
"on generated sessions" are recomputed by ``phi.session_features`` from the generated calls.
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

import agentgen  # noqa: F401  (sets MKL_THREADING_LAYER)
from agentgen.sessions import phi
from agentgen.sessions import target as T
from agentgen.sessions.generate import Model, fit, generate_sessions, pilot
from agentgen.sessions.sampler import fit_sampler
from agentgen.sessions.types import to_unified

from .evaluate import load, split_developers

OUT = Path(__file__).resolve().parent / "out" / "w6_target"
SECTIONS = ("control", "range", "tailcap", "cond", "fanout")
SECONDS = ("duration_s", "tool_wait_med_s", "human_pause_med_s")
LINEAR = {*phi.LINEAR_FEATURES, "provider"}

# acceptance tolerances of the control check (stated in TARGET_NOTES.md)
TOL_SCALE = 0.15        # |ln(achieved / target)| for medians and geometric means
TOL_SHARE = 0.02        # absolute, for shares
CALIBRATIONS = (None, "rows", "sessions")   # what the constraints are imposed on (solve_weights(pilot=...))
BAND = 0.25             # a move within +-25% (+ noise) of the move predicted from the data counts as explained
NOVELTY_LO, NOVELTY_HI = 0.5, 2.0


# ------------------------------------------------------------------------------ helpers
def tr(col: str, x) -> np.ndarray:
    """Comparison scale: linear for shares and provider, log10(x + 0.01 s) for times, log10(1 + x) otherwise."""
    x = np.asarray(x, dtype=float)
    if col in LINEAR:
        return x
    return np.log10(np.clip(x, 0, None) + (0.01 if col in SECONDS else 1.0))


def gen_features(model: Model, n: int, seed: int, **kw) -> pd.DataFrame:
    """Generate ``n`` sessions and recompute their features from the calls (+ ``donor`` id)."""
    S = generate_sessions(model, n, seed=seed, **kw)
    g = phi.session_features(to_unified(S, validate=False), engine="closed")
    donor = {s.id: s.provenance.get("row") for s in S}
    g["donor"] = g["session_id"].map(donor)
    return g


def dup_share(donors) -> float:
    d = pd.Series(donors)
    return float(1.0 - d.nunique() / max(len(d), 1))


def weighted_top_share(x, w=None, q: float = 0.05) -> float:
    """Share of sum(w x) held by the sessions that make up the top ``q`` of the weight mass."""
    x = np.asarray(x, float)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    o = np.argsort(-x, kind="mergesort")
    x, w = x[o], w[o] / w.sum()
    c = np.cumsum(w)
    take = np.clip(q - (c - w), 0, w)          # weight of each row that falls inside the top q mass
    return float((take * x).sum() / (w * x).sum())


class Novelty:
    """Nearest-training-row distances in phi's novelty space, with a reweighted held-out reference."""

    def __init__(self, train: pd.DataFrame, heldout: pd.DataFrame):
        self.train, self.heldout = train, heldout
        self.Zt, (self.Zh,), _ = phi._novelty_space(train, [heldout])
        self.dh = phi.nn_distance(self.Zh, self.Zt)

    def of(self, feats: pd.DataFrame) -> np.ndarray:
        _, (Z,), _ = phi._novelty_space(self.train, [feats])
        return phi.nn_distance(Z, self.Zt)

    def ratio(self, feats: pd.DataFrame, diag: dict | None = None) -> tuple:
        """(median NN distance of feats, the same for held-out rows tilted like the target, ratio)."""
        d = float(np.median(self.of(feats)))
        wh = None if diag is None else T.tilt_weights(self.heldout, diag)
        ref = T.weighted_quantile(self.dh, 0.5, wh)
        return d, ref, d / max(ref, 1e-12)


def md(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if v != v else floatfmt.format(v)
        return str(v)
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def emit(name: str, df: pd.DataFrame, title: str):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n### {title}\n\n{md(df)}\n", flush=True)


def stat_error(kind: str, achieved: float, target: float) -> tuple:
    """(error, tolerance, within): log-ratio for scale statistics, absolute difference for shares."""
    if kind == "share":
        e = achieved - target
        return e, TOL_SHARE, abs(e) <= TOL_SHARE
    e = float(np.log(achieved / target)) if achieved > 0 and target > 0 else float("nan")
    return e, TOL_SCALE, abs(e) <= TOL_SCALE


class Setup:
    def __init__(self, split: int = 0, sampler_kw: dict | None = None):
        t0 = time.time()
        df = load("tracelab")
        self.train_df, test_df = split_developers(df, split)
        self.model = fit(self.train_df, sampler_kw=sampler_kw)
        self.F = self.model.features
        self.H = phi.session_features(test_df, extra=True, engine="closed")
        self.nov = Novelty(self.F, self.H)
        self.cols = [c for c in phi.FEATURES if self.F[c].notna().any()]
        self._nocap = None
        print(f"setup: {len(self.F)} training sessions, {len(self.H)} held-out, fit in {time.time() - t0:.0f} s", flush=True)

    def pilot(self, level):
        """Pilot rows for calibrated targets (None: plain weights on the training rows)."""
        if level is None:
            return None
        t0 = time.time()
        fresh = "pilot" not in self.model.meta or not any(k[0] == level for k in self.model.meta["pilot"])
        p = pilot(self.model, level)
        if fresh:
            print(f"pilot ({level}): {len(p)} rows in {time.time() - t0:.0f} s", flush=True)
        return p

    @property
    def nocap(self) -> Model:
        if self._nocap is None:
            self._nocap = Model(sampler=fit_sampler(self.F, tail_cap=None), calls=self.model.calls, features=self.F)
        return self._nocap


# ------------------------------------------------------------------------------ control
def control_targets(F: pd.DataFrame) -> dict:
    prov1 = float((F["provider"] == 1).mean())
    return {
        "duration x0.5": T.Quantile("duration_s", 0.5, factor=0.5),
        "duration x2": T.Quantile("duration_s", 0.5, factor=2.0),
        "duration dist x0.5": T.Shift("duration_s", 0.5),
        "duration dist x2": T.Shift("duration_s", 2.0),
        "calls x2": T.Quantile("calls", 0.5, factor=2.0),
        "calls gmean x2": T.Mean("calls", factor=2.0),
        "tool wait x2": T.Quantile("tool_wait_med_s", 0.5, factor=2.0),
        "compaction share x2": T.Share("compacted", factor=2.0),
        "provider mix flipped": T.Mixture("provider", {0: prov1, 1: 1 - prov1}),
        "calls>50 share x2": T.Share("calls > 50", factor=2.0),
        "combined": T.Target([T.Quantile("duration_s", 0.5, factor=2.0), T.Share("compacted", factor=2.0),
                              T.Mixture("provider", {0: 0.5, 1: 0.5}), T.Quantile("tool_wait_med_s", 0.5, factor=2.0)]),
    }


def _targeted_features(diag: dict) -> set:
    out = set()
    for c in diag["resolved"].constraints:
        if hasattr(c, "feature"):
            out.add(c.feature)
        else:
            out.update(T.Bucket.of(c.where).columns if isinstance(c.where, (str, dict, T.Bucket)) else [])
    return {{"compacted": "compactions", "has_fanout": "children"}.get(c, c) for c in out}


def section_control(S: Setup, n: int, base_seeds: int, tgt_seeds: int, n_rows: int):
    F, cols = S.F, S.cols
    t0 = time.time()
    base = [gen_features(S.model, n, seed=100 + i) for i in range(base_seeds)]
    print(f"control: {base_seeds} unweighted runs of {n} sessions in {time.time() - t0:.0f} s", flush=True)
    pairs = list(itertools.combinations(range(base_seeds), 2))
    noise = {c: np.array([T.weighted_w1(tr(c, base[i][c]), tr(c, base[j][c])) for i, j in pairs]) for c in cols}
    thr = {c: float(np.nanmean(v) + 2 * np.nanstd(v)) for c, v in noise.items()}
    emit("control_noise", pd.DataFrame([{"feature": c, "seed-to-seed W1 (mean)": np.nanmean(noise[c]),
                                         "sd": np.nanstd(noise[c]), "noise threshold (mean + 2 sd)": thr[c],
                                         "real vs unweighted generator W1": T.weighted_w1(tr(c, F[c]), tr(c, pd.concat(base)[c]))}
                                        for c in cols]),
         f"Seed-to-seed noise of the unweighted generator ({base_seeds} runs of {n} sessions; W1 on the comparison scale)")

    stat_rows, move_rows, summary = [], [], []
    for name, tgt in control_targets(F).items():
        for cal in CALIBRATIONS:
            w, diag = T.solve_weights(F, tgt, pilot=S.pilot(cal))
            x = S.model.sampler.sample(n_rows, np.random.default_rng(7), weights=w)
            gens = [gen_features(S.model, n, seed=200 + i, weights=w) for i in range(tgt_seeds)]
            m_real, m_rows = T.measure(F, diag, w), T.measure(x, diag)
            m_gen = [T.measure(g, diag) for g in gens]
            m_base = [T.measure(g, diag) for g in base]
            m_real0 = T.measure(F, diag)
            ok_stat = True
            worst = 0.0
            for r in diag["constraints"]:
                lab, kind = r["constraint"], ("share" if r["stat"] == "share" else "scale")
                g = float(np.mean([m[lab] for m in m_gen]))
                b = np.array([m[lab] for m in m_base])
                err, tol, ok = stat_error(kind, g, r["target"])
                ok_stat &= ok
                worst = max(worst, abs(err) / tol)
                stat_rows.append({"target": name, "calibration": str(cal), "statistic": lab, "real, unweighted": m_real0[lab], "target value": r["target"],
                                  "real, weighted": m_real[lab], "sampled rows": m_rows[lab], "generated": g,
                                  "generated, unweighted": float(b.mean()), "seed sd (unweighted)": float(b.std()),
                                  "error": err, "tolerance": tol, "within": "yes" if ok else "NO"})
            targeted = _targeted_features(diag)
            verdicts = {}
            for c in cols:
                move = float(np.nanmean([T.weighted_w1(tr(c, g[c]), tr(c, b[c])) for g in gens for b in base]))
                exp = T.weighted_w1(tr(c, F[c]), tr(c, F[c]), w, None)
                if c in targeted:
                    v = "target"
                elif move < (1 - BAND) * exp - thr[c]:
                    v = "under"
                elif move <= thr[c]:
                    v = "noise"
                elif move <= (1 + BAND) * exp + thr[c]:
                    v = "corr"
                else:
                    v = "OVER"
                verdicts[c] = v
                move_rows.append({"target": name, "calibration": str(cal), "feature": c, "move (generated)": move, "noise threshold": thr[c],
                                  "move expected from data": exp, "verdict": v})
            cnt = {k: sum(v == k for v in verdicts.values()) for k in ("noise", "corr", "under", "OVER")}
            d, ref, ratio = S.nov.ratio(gens[0], diag)
            passed = ok_stat and cnt["OVER"] == 0
            summary.append({"target": name, "calibration": str(cal), "ESS": diag["ess"], "max weight / uniform": diag["max_weight_ratio"],
                            "targeted statistic": "within" if ok_stat else "MISSED", "worst error / tolerance": worst,
                            "others: noise": cnt["noise"], "corr": cnt["corr"], "under": cnt["under"], "OVER": cnt["OVER"],
                            "features over / under": ", ".join(f"{c} ({v})" for c, v in verdicts.items() if v in ("OVER", "under")),
                            "novelty ratio": ratio, "duplicate donors": dup_share(gens[0]["donor"]),
                            "verdict": "pass" if passed else "FAIL"})
            print(f"control: {name} [{cal}] done ({time.time() - t0:.0f} s)", flush=True)
    emit("control_summary", pd.DataFrame(summary), "Control check: summary per target")
    emit("control_stat", pd.DataFrame(stat_rows),
         "Targeted statistic: weighted real rows vs sampled feature rows vs generated sessions (blur)")
    mv = pd.DataFrame(move_rows)
    emit("control_moves", mv, "Move of every feature per target (W1 on the comparison scale)")
    mv = mv.assign(cell=[f"{m:.3f}/{e:.3f} {v}" for m, e, v in zip(mv["move (generated)"], mv["move expected from data"], mv["verdict"])])
    for cal in CALIBRATIONS:
        wide = mv[mv["calibration"] == str(cal)].pivot(index="feature", columns="target", values="cell")
        wide = wide.reindex(cols)[list(control_targets(F))].reset_index()
        emit(f"control_moves_wide_{cal}", wide, f"Same, wide (calibration = {cal}): generated move / expected move, verdict")


# -------------------------------------------------------------------------------- range
def range_dims(F: pd.DataFrame, quick: bool) -> dict:
    pw = lambda lo, hi, step=2: [2.0 ** k for k in range(lo, hi + 1, step) if k != 0]
    dims = {
        "duration median": ("factor", pw(-6, 12), lambda v: T.Quantile("duration_s", 0.5, factor=v)),
        "duration distribution (deciles)": ("factor", pw(-4, 6), lambda v: T.Shift("duration_s", v)),
        "calls median": ("factor", [1 / 8, 1 / 4, 1 / 2, 2, 4, 8, 16, 32, 64], lambda v: T.Quantile("calls", 0.5, factor=v)),
        "calls geometric mean": ("factor", [1 / 8, 1 / 4, 1 / 2, 2, 4, 8, 16, 32], lambda v: T.Mean("calls", factor=v)),
        "tool-wait median": ("factor", pw(-4, 10), lambda v: T.Quantile("tool_wait_med_s", 0.5, factor=v)),
        "compaction share": ("share", [0.01, 0.03, 0.2, 0.4, 0.6, 0.8, 0.9, 0.97], lambda v: T.Share("compacted", v)),
        "provider share (openai)": ("share", [0.005, 0.03, 0.1, 0.5, 0.7, 0.9, 0.97, 0.995],
                                    lambda v: T.Mixture("provider", {0: 1 - v, 1: v})),
        "share with calls > 50": ("share", [0.02, 0.05, 0.1, 0.5, 0.7, 0.8, 0.9, 0.95], lambda v: T.Share("calls > 50", v)),
    }
    if quick:
        dims = {k: (a, b[::2], c) for k, (a, b, c) in dims.items()}
    return dims


def section_range(S: Setup, n: int, call_budget: float):
    F = S.F
    g0 = gen_features(S.model, n, seed=300)
    d0, ref0, ratio0 = S.nov.ratio(g0)
    print(f"range: unweighted generator: duplicate donors {dup_share(g0['donor']):.3f}, NN median {d0:.3f}, "
          f"held-out {ref0:.3f}, novelty ratio {ratio0:.2f}", flush=True)
    rows = []
    for dim, (unit, values, make) in range_dims(F, S.quick).items():
        for v in values:
            w0, diag0 = T.solve_weights(F, make(v), min_ess=0, on_refuse="return")
            w, diag = T.solve_weights(F, make(v), min_ess=0, on_refuse="return", pilot=S.pilot("sessions"))
            row = {"dimension": dim, unit: v, "status": diag0["status"], "weights": "calibrated"}
            if w0 is None:
                rows.append(row)
                continue
            if w is None:                                      # the generator cannot realise it: show the plain weights
                w, diag, row["weights"] = w0, diag0, "plain (calibration " + diag["status"] + ")"
            med = [r for r in diag["constraints"] if r["stat"] == "median"]
            main = med[0] if med else diag["constraints"][-1]
            wcalls = float((w * F["calls"]).sum())
            n_gen = int(np.clip(call_budget / wcalls, 100, n))
            g = gen_features(S.model, n_gen, seed=301, weights=w)
            m = T.measure(g, diag)
            errs = [stat_error("share" if r["stat"] == "share" else "scale", m[r["constraint"]], r["target"])
                    for r in diag["constraints"]]
            err = max(errs, key=lambda e: abs(e[0]) / e[1] if e[0] == e[0] else np.inf)
            d, ref, ratio = S.nov.ratio(g, diag)
            row.update({"target": main["target"], "plain ESS": diag0["ess"],
                        "generated": m[main["constraint"]], "worst error": err[0], "within": "yes" if err[2] else "NO",
                        "ESS": diag["ess"], "ESS / n": diag["ess_frac"], "max weight / uniform": diag["max_weight_ratio"],
                        "sessions generated": n_gen, "duplicate donors": dup_share(g["donor"]),
                        "expected at 1000 draws": T.expected_duplicate_share(w, 1000),
                        "NN median": d, "NN held-out (tilted)": ref, "novelty ratio": ratio})
            row["usable"] = "yes" if (err[2] and diag["ess"] >= T.default_min_ess(len(F))
                                      and NOVELTY_LO <= ratio <= NOVELTY_HI) else "no"
            rows.append(row)
        print(f"range: {dim} done", flush=True)
    df = pd.DataFrame(rows)
    for dim, part in df.groupby("dimension", sort=False):
        emit("range_" + "".join(ch if ch.isalnum() else "_" for ch in dim), part.drop(columns="dimension").dropna(axis=1, how="all"),
             f"Range: {dim} (unweighted generator: duplicate donors {dup_share(g0['donor'].iloc[:n]):.2f} at {n} draws, novelty ratio {ratio0:.2f})")
    df.to_csv(OUT / "range.csv", index=False)


# ------------------------------------------------------------------------------ tail cap
def section_tailcap(S: Setup, n: int, n_rows: int, call_budget: float):
    F = S.F
    targets = {
        "none (unweighted)": None,
        "duration median x16": T.Quantile("duration_s", 0.5, factor=16.0),
        "calls median x8": T.Quantile("calls", 0.5, factor=8.0),
        "calls geometric mean x4": T.Mean("calls", factor=4.0),
        "share with calls > 500 = 0.5": T.Share("calls > 500", 0.5),
    }
    rows = []
    for name, tgt in targets.items():
        if tgt is None:
            w, diag = np.full(len(F), 1.0 / len(F)), None
        else:
            w, diag = T.solve_weights(F, tgt, min_ess=0)
        gain = S.model.sampler.gain
        n_gen = int(np.clip(call_budget / float((w * F["calls"]).sum()), 100, n))
        for variant, model in (("cap 1 (default)", S.model), ("no cap", S.nocap)):
            x = model.sampler.sample(n_rows, np.random.default_rng(11), weights=w)
            _, ref, _ = S.nov.ratio(x, diag)
            row = {"target": name, "sampler": variant, "ESS": T.ess(w),
                   "mean noise gain of drawn donors": float((w * gain).sum()), "donor mass with gain < 0.5": float(w[gain < 0.5].sum())}
            if diag is not None:
                c = diag["constraints"][0]
                row.update({"target value": c["target"], "sampled rows": T.measure(x, diag)[c["constraint"]]})
            row.update({"mean calls: weighted real": float((w * F["calls"]).sum()), "mean calls: sampled rows": float(x["calls"].mean()),
                        "calls p99: weighted real": T.weighted_quantile(F["calls"], 0.99, w),
                        "calls p99: sampled rows": float(np.quantile(x["calls"], 0.99)),
                        "max calls: real": float(F["calls"].max()), "max calls: sampled rows": float(x["calls"].max()),
                        "top-5% call share: weighted real": weighted_top_share(F["calls"], w),
                        "top-5%: sampled rows": weighted_top_share(x["calls"]),
                        "novelty ratio (sampled rows)": float(np.median(S.nov.of(x))) / max(ref, 1e-12)})
            # generate_sessions draws its rows from default_rng(seed) first: the same call here tells the cost in advance
            planned = float(model.sampler.sample(n_gen, np.random.default_rng(400), weights=w)["calls"].sum())
            row["calls planned for generation"] = planned
            if planned <= 4 * call_budget:
                g = gen_features(model, n_gen, seed=400, weights=w)
                if diag is not None:
                    row["generated"] = T.measure(g, diag)[diag["constraints"][0]["constraint"]]
                row.update({"top-5%: generated": weighted_top_share(g["calls"]),
                            "novelty ratio (generated)": S.nov.ratio(g, diag)[2], "sessions generated": n_gen})
            rows.append(row)
        print(f"tailcap: {name} done", flush=True)
    emit("tailcap", pd.DataFrame(rows), "Tail cap under reweighting")


# ---------------------------------------------------------------------------------- cond
def section_cond(S: Setup, n: int, n_rows: int):
    F = S.F
    buckets = ["600 <= duration_s < 3600", "duration_s >= 3600", "duration_s < 60", "calls > 50", "calls <= 5",
               "5 < calls <= 50", "compacted", "provider == 1", "calls > 50 & provider == 1", "tool_wait_med_s >= 1",
               "calls > 2000"]
    rows = []
    for b in buckets:
        w, diag = T.bucket_weights(F, b, on_refuse="return")
        row = {"bucket": b, "training rows": diag.get("n_support"), "share of training": diag.get("n_support", 0) / len(F),
               "status": diag["status"]}
        if w is not None:
            x = S.model.sampler.sample(n_rows, np.random.default_rng(5), weights=w)
            g = gen_features(S.model, n, seed=500, cond=b)
            _, acc = T.sample_in_bucket(S.model.sampler, n_rows, np.random.default_rng(6), b, F, weights=w)
            gr = gen_features(S.model, n, seed=501, cond=b, cond_mode="reject")
            row.update({"in bucket: sampled rows": float(T.in_bucket(x, b).mean()),
                        "generated (donor mode)": float(T.in_bucket(g, b).mean()),
                        "acceptance (reject mode)": acc,
                        "generated (reject mode)": float(T.in_bucket(gr, b).mean()),
                        "duplicate donors": dup_share(g["donor"])})
        rows.append(row)
    emit("cond", pd.DataFrame(rows), f"Conditioning by bucket ({n} generated sessions per bucket)")


# -------------------------------------------------------------------------------- fanout
def section_fanout(n_rows: int):
    df = load("weka_full")
    f = phi.session_features(df, extra=True, engine="closed")
    roots = f[f["parent_session_id"].isna()].reset_index(drop=True)
    s = fit_sampler(roots)
    base = float((roots["children"] > 0).mean())
    print(f"fanout: {len(roots)} Weka roots, {base:.3f} spawn subagents", flush=True)
    rows = []
    cases = [(f"share(has_fanout) = {v}", T.Share("has_fanout", v), None) for v in (0.1, 0.25, 0.75, 0.9, 0.98)]
    cases += [(f"median(children) x{k:g} among spawning roots", T.Quantile("children", 0.5, factor=k), "has_fanout")
              for k in (0.5, 2.0, 4.0, 8.0)]
    cases += [(f"share(max_live_children >= 3) = {v} among spawning roots", T.Share("max_live_children >= 3", v), "has_fanout")
              for v in (0.6,)]
    cases += [("cond: has_fanout", None, "has_fanout"), ("cond: !has_fanout", None, "!has_fanout"),
              ("cond: children >= 10", None, "children >= 10")]
    for label, tgt, cond in cases:
        try:
            w, diag = T.resolve_weights(roots, target=tgt, cond=cond)
        except T.TargetError as e:
            w, diag = None, e.diagnostics
        row = {"case": label, "status": diag["status"], "ESS": diag.get("ess"), "max weight / uniform": diag.get("max_weight_ratio")}
        if w is not None:
            x = s.sample(n_rows, np.random.default_rng(3), weights=w)
            if cond is not None:
                row["sampled rows inside the bucket"] = float(T.in_bucket(x, cond).mean())
            if tgt is not None:
                c = diag["constraints"][0]
                xin = x[T.in_bucket(x, cond)] if cond is not None else x
                row.update({"base": c["base"], "target": c["target"], "weighted real": c["achieved"],
                            "sampled rows": T.measure(xin, diag)[c["constraint"]]})
            row["duplicate donors at 200 draws"] = T.expected_duplicate_share(w, 200)
        else:
            row["reason"] = diag["reason"][:120]
        rows.append(row)
    emit("fanout", pd.DataFrame(rows), "Fan-out targets on Weka roots (feature rows only)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", default=",".join(SECTIONS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n", type=int, default=None, help="generated sessions per run (default 3000; quick 1000)")
    ap.add_argument("--split", type=int, default=0)
    a = ap.parse_args(argv)
    sections = [s for s in a.sections.split(",") if s]
    bad = set(sections) - set(SECTIONS)
    if bad:
        ap.error(f"unknown sections {sorted(bad)}")
    n = a.n or (1000 if a.quick else 3000)
    n_rows = 5000 if a.quick else 20000
    budget = 2e5 if a.quick else 6e5        # calls per generation run in the sweeps (tail targets make sessions long)
    t0 = time.time()
    S = None
    if set(sections) - {"fanout"}:
        S = Setup(a.split)
        S.quick = a.quick
    if "control" in sections:
        section_control(S, n, base_seeds=4 if a.quick else 6, tgt_seeds=1 if a.quick else 3, n_rows=n_rows)
    if "range" in sections:
        section_range(S, n if a.quick else 4000, budget)
    if "tailcap" in sections:
        section_tailcap(S, min(n, 2000), n_rows, budget)
    if "cond" in sections:
        section_cond(S, min(n, 1000), n_rows)
    if "fanout" in sections:
        section_fanout(n_rows)
    print(f"done in {time.time() - t0:.0f} s; tables in {OUT}")


if __name__ == "__main__":
    main()
