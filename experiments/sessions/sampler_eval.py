"""W2 evaluation in feature space: sampled x_s against held-out real x_s.

    python -m experiments.sessions.sampler_eval            # selection + full grid (about 25 min)
    python -m experiments.sessions.sampler_eval --quick    # selection + a short grid

Protocol: the standard developer splits and generator seeds of ``evaluate.py``. For each split the
sampler is fit on the training developers' feature rows and asked for as many rows as there are
held-out sessions. Anchors: ``floor`` (training rows vs. held-out rows), ``replay`` (h = 0),
``indep`` (each column of the training rows permuted independently: exact marginals, no joint
structure; the failure mode of the earlier generator), and ``bad`` (the i.i.d.-per-request anchor
of the shared harness, read from ``out/_anchors``, for the metrics it has).

Metrics (errors against held-out unless noted)
  f_<feature>, f_calls_per_turn   W1 as in ``phi.compare_summaries``
  joint_energy                    ``phi.joint_distance`` on (turns, calls, tokens/turn)
  top5_share                      |diff| of the call share of the top 5% of sessions
  corr_mae, corr_max              mean / max |diff| of pairwise Spearman correlations
  p_calls1, p_calls_le3, p_turns1 |diff| of the share of single-call / very short / one-turn sessions
  novelty_*                       ``phi.novelty`` (not errors)
  invalid                         share of rows violating any validity constraint (not an error)

Bandwidth: ``sampler.select_bandwidth`` on the TRAINING developers of each split (5 folds by
developer), so the choice never sees the held-out developers. The configs ``cv`` (tail cap 1) and
``cv_nocap`` use that choice; ``default`` is the sampler's fixed default setting. Grid names:
cap_* (knn_cov, tail cap 1), nocap_* (no cap), shrink_* (variance-preserving), interp_*.
Outputs in ``out/w2_sampler/``: curve.csv (long), loglik_cv.csv, loglik_outer.csv, summary.csv.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import agentgen  # noqa: F401
from agentgen.sessions import phi
from agentgen.sessions import sampler as S

from . import evaluate as ev

OUT = ev.OUT / "w2_sampler"
HS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0)
KS = (10, 20, 50, 100)
K_ALL = 100000                    # more than any stratum: one covariance per stratum
CORR_COLS = [c for c in phi.FEATURES if c not in ("children", "max_live_children")]
KEY = ["joint_energy", "top5_share", "novelty_median_ratio"]


def with_derived(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        x["calls_per_turn"] = x["calls"] / x["turns"]
        x["tokens_per_turn"] = x["total_tokens"] / x["turns"]
    return x


def feature_metrics(test: pd.DataFrame, synth: pd.DataFrame, train: pd.DataFrame | None = None) -> dict:
    synth = with_derived(synth)
    e = {}
    for c in phi.FEATURES:
        if c == "provider":
            e["f_provider"] = float(abs(test[c].mean() - synth[c].mean()))
        else:
            e[f"f_{c}"] = phi.w1(test[c], synth[c], log=c not in phi.LINEAR_FEATURES)
    e["f_calls_per_turn"] = phi.w1(test["calls_per_turn"], synth["calls_per_turn"])
    e["joint_energy"] = phi.joint_distance(test, synth)
    e["top5_share"] = abs(phi.top_share(test["calls"].to_numpy()) - phi.top_share(synth["calls"].to_numpy()))
    cols = [c for c in CORR_COLS if test[c].notna().any()]
    d = (test[cols].corr(method="spearman") - synth[cols].corr(method="spearman")).to_numpy()
    d = np.abs(d[np.triu_indices(len(cols), 1)])
    e["corr_mae"], e["corr_max"] = float(np.nanmean(d)), float(np.nanmax(d))
    for name, fn in (("p_calls1", lambda x: (x["calls"] == 1).mean()), ("p_calls_le3", lambda x: (x["calls"] <= 3).mean()),
                     ("p_turns1", lambda x: (x["turns"] == 1).mean())):
        e[name] = float(abs(fn(test) - fn(synth)))
    e["invalid"] = float(max(S.check_validity(synth).values()))
    if train is not None:
        e.update(phi.novelty(train, synth, test))
    return e


def indep(train: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Independent marginals: every column resampled on its own (tool mix kept as one block)."""
    rng = np.random.default_rng(seed)
    blocks = [[c] for c in phi.FEATURES if c not in phi.TOOL_SHARE] + [list(phi.TOOL_SHARE), ["total_tokens"]]
    out = {}
    for b in blocks:
        i = rng.integers(0, len(train), n)
        for c in b:
            out[c] = train[c].to_numpy()[i]
    return pd.DataFrame(out)


def configs(quick: bool) -> list:
    hs = (0.3, 1.0, 3.0) if quick else HS
    ks = (20,) if quick else KS
    cf = [dict(name="replay", method="knn_cov", k=20, h=0.0), dict(name="indep"), dict(name="cv"), dict(name="cv_nocap"),
          dict(name="default", method="knn_cov", k=S.DEFAULT_K, h=S.DEFAULT_H, cap=S.DEFAULT_TAIL_CAP)]
    cf += [dict(name=f"cap_k{k}_h{h:g}", method="knn_cov", k=k, h=h, cap=1.0) for k in ks for h in hs]
    cf += [dict(name=f"nocap_k{k}_h{h:g}", method="knn_cov", k=k, h=h) for k in ((20,) if quick else (20, 100)) for h in hs]
    cf += [dict(name=f"shrink_k20_h{h:g}", method="knn_cov", k=20, h=h, shrink=True) for h in ((1.0,) if quick else (0.5, 1.0, 2.0, 5.0))]
    cf += [dict(name=f"nocap_kall_h{h:g}", method="knn_cov", k=K_ALL, h=h) for h in ((1.0,) if quick else (0.3, 1.0, 3.0))]
    cf += [dict(name=f"interp_k{k}_h{h:g}", method="interp", k=k, h=h)
           for k in ((20,) if quick else (5, 20, 100)) for h in ((1.0,) if quick else (0.5, 1.0, 1.5, 2.0, 3.0))]
    return cf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ridge", type=float, default=None, help="ridge of the grid (default: sampler default)")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    tic = time.time()
    feats = phi.session_features(ev.load(), extra=True, engine="closed")
    ridge = S.DEFAULT_RIDGE if a.ridge is None else a.ridge
    anc = pd.read_csv(ev.OUT / "_anchors" / "metrics.csv") if (ev.OUT / "_anchors" / "metrics.csv").exists() else None
    rows, cv_rows, outer_rows = [], [], []
    for sp in ev.SPLITS:
        train, test = ev.split_developers(feats, sp)
        train, test = train.reset_index(drop=True), test.reset_index(drop=True)
        n = len(test)
        ks = KS if not a.quick else (20,)
        best, table = S.select_bandwidth(train, ks=ks, seed=sp, tail_cap=1.0)
        best0, table0 = S.select_bandwidth(train, ks=ks, seed=sp, tail_cap=None)
        cv_rows += [table.assign(split=sp, cap=1.0), table0.assign(split=sp, cap=np.nan)]
        print(f"[split {sp}] train {len(train)} / held-out {n} rows | CV choice cap=1 {best} | no cap {best0} "
              f"({time.time() - tic:.0f}s)", flush=True)
        fits = {}

        def fit(k, cap=None, shrink=False):
            key = (k, cap, shrink)
            if key not in fits:
                fits[key] = S.fit_sampler(train, k=k, ridge=ridge, tail_cap=cap, shrink=shrink)
            return fits[key]
        for k in ks:
            for cap, shrink in ((1.0, False), (None, False), (None, True)):
                if shrink and k != 20:
                    continue
                s = fit(k, cap, shrink)
                for r in (0.05, 0.1, 0.2):
                    s.ridge = r
                    outer_rows.append(S.heldout_loglik(s, test, (*HS, 10.0), seed=sp).assign(
                        split=sp, k=k, ridge=r, cap=cap, shrink=shrink))
                s.ridge = ridge
        fl = feature_metrics(test, train, train)
        for seed in ev.SEEDS:
            rows += [dict(split=sp, seed=seed, config="floor", method="", k=np.nan, h=np.nan, metric=m, value=v)
                     for m, v in fl.items() if not m.startswith("novelty")]
            if anc is not None:
                b = anc[(anc["variant"] == "bad") & (anc["split"] == sp) & (anc["seed"] == seed)]
                rows += [dict(split=sp, seed=seed, config="bad", method="", k=np.nan, h=np.nan, metric=m, value=v)
                         for m, v in zip(b["metric"], b["value"]) if m in fl]
                if seed == ev.SEEDS[0]:   # same numbers as the shared harness?
                    f0 = anc[(anc["variant"] == "floor") & (anc["split"] == sp) & (anc["seed"] == seed)].set_index("metric")["value"]
                    for m in ("joint_energy", "top5_share", "f_calls"):
                        assert abs(f0[m] - fl[m]) < 1e-9, (m, f0[m], fl[m])
            for c in configs(a.quick):
                rng = np.random.default_rng([sp, seed, 7])
                if c["name"] == "indep":
                    x, meth, k, h = indep(train, n, rng), "indep", np.nan, np.nan
                elif c["name"] in ("cv", "cv_nocap"):
                    b, cap = (best, 1.0) if c["name"] == "cv" else (best0, None)
                    s = fit(b["k"], cap)
                    s.ridge = b["ridge"]
                    x, meth, k, h = s.sample(n, rng, h=b["h"]), "knn_cov", b["k"], b["h"]
                    s.ridge = ridge
                else:
                    meth, k, h = c["method"], c["k"], c["h"]
                    x = fit(k, c.get("cap"), c.get("shrink", False)).sample(n, rng, h=h, method=meth)
                e = feature_metrics(test, x, train)
                rows += [dict(split=sp, seed=seed, config=c["name"], method=meth, k=k, h=h, metric=m, value=v)
                         for m, v in e.items()]
            print(f"  seed {seed} done ({time.time() - tic:.0f}s)", flush=True)
    long = pd.DataFrame(rows)
    long.to_csv(OUT / "curve.csv", index=False)
    pd.concat(cv_rows, ignore_index=True).to_csv(OUT / "loglik_cv.csv", index=False)
    pd.concat(outer_rows, ignore_index=True).to_csv(OUT / "loglik_outer.csv", index=False)
    t = summary(long)
    t.to_csv(OUT / "summary.csv")
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    print(t[["floor", "sd", "replay", "indep", "bad", "default", "cv", "cv_nocap"]].round(3).to_string())
    print("\ntrade-off (mean over split x seed):")
    print(tradeoff(long).round(3).to_string())
    print(f"done in {time.time() - tic:.0f}s; wrote {OUT}")


def summary(long: pd.DataFrame) -> pd.DataFrame:
    """metric x config means, plus ``sd`` = sd of the floor over splits (the harness's yardstick)."""
    t = long.groupby(["metric", "config"])["value"].mean().unstack("config")
    fl = long[long["config"] == "floor"].drop_duplicates(["split", "metric"])
    t.insert(0, "sd", fl.groupby("metric")["value"].std())
    return t


def tradeoff(long: pd.DataFrame) -> pd.DataFrame:
    t = summary(long)
    g = long.drop_duplicates("config").set_index("config")[["method", "k", "h"]]
    out = g.join(t.loc[KEY + ["corr_mae", "f_calls", "f_duration_s", "p_calls1", "novelty_dup_share"]].T)
    for m in ("joint_energy", "top5_share"):
        out[f"{m}_ok"] = out[m] <= t.loc[m, "floor"] + t.loc[m, "sd"]
    return out


if __name__ == "__main__":
    main()
