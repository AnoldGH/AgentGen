"""W3 diagnostics that the shared harness does not report.

    python -m experiments.sessions.calls_validate            # writes out/calls/validate.json, agentgen/sessions/calls_model.yaml

1. fits the kept design on all of TraceLab and writes the model record (YAML);
2. realization: features recomputed from sessions generated for the exact training rows;
3. within-session dependence: lag-1 correlation of per-call residuals, real vs. each design;
4. turn lengths: KS between real and generated turn lengths given the real (turns, calls);
5. compaction: free-running hazard on TraceLab rows, and out of population on Copilot-Azure
   (the model is NOT refitted: Copilot rows have no provider, so the pooled hazard is used).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import agentgen  # noqa: F401
from agentgen.sessions import phi
from agentgen.sessions.calls import fit_calls
from agentgen.sessions.types import to_unified

from .evaluate import OUT, ROOT, load
from .variants_calls import generate_from_rows

NOMINAL = np.array([32e3, 64e3, 128e3, 200e3, 272e3, 400e3, 1e6])


def lag1(d: pd.DataFrame) -> dict:
    """Lag-1 correlation of log residuals (value / session median) over consecutive calls inside a turn."""
    first = d["first"].to_numpy(bool)
    ts = d["turn_start"].to_numpy(bool)
    code = d["_s"].to_numpy()
    ns = code.max() + 1
    inn = d["in_tokens"].to_numpy(float)
    prev = np.where(first, np.nan, np.roll(inn, 1))
    comp = d["compaction"].to_numpy(bool)
    with np.errstate(invalid="ignore"):
        app = ~first & ~comp & ~(inn < prev) & ~ts
    out = {}
    for name, v, m, eps in (("new_tokens", d["new_tokens"].to_numpy(float), app, 1.0),
                            ("tool_wait", d["gap"].to_numpy(float), ~first & ~ts, 0.01),
                            ("out_tokens", d["out_tokens"].to_numpy(float), ~first, 1.0)):
        med = phi._gmedian(v, m, code, ns)[code]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.log((v + eps) / (med + eps))
        pair = m & np.r_[False, m[:-1]] & ~first
        a, b = r[pair], np.roll(r, 1)[pair]
        ok = np.isfinite(a) & np.isfinite(b)
        out[name] = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return out


def realization(f: pd.DataFrame, g: pd.DataFrame) -> dict:
    out = {}
    for c in ("turns", "calls", "first_prompt", "compactions"):
        out[c + "_exact"] = float((f[c].to_numpy() == g[c].to_numpy()).mean())
    for c in ("new_tokens_med", "out_tokens_med", "tool_wait_med_s", "human_pause_med_s", "duration_s",
              "cacheable_share", *phi.TOOL_SHARE):
        a, b = f[c].to_numpy(float), g[c].to_numpy(float)
        m = ~(np.isnan(a) | np.isnan(b))
        e = np.abs(a - b)[m]
        rel = e / np.maximum(np.abs(a[m]), 1e-9)
        out[c] = {"nan_mismatch": int((np.isnan(a) != np.isnan(b)).sum()), "abs_err_median": float(np.median(e)),
                  "abs_err_q99": float(np.quantile(e, .99)), "abs_err_max": float(e.max()),
                  "share_rel_err_gt_1pct": float((rel > 0.01).mean())}
    return out


def turn_lengths(d: pd.DataFrame) -> np.ndarray:
    return np.bincount(np.cumsum(d["turn_start"].to_numpy(bool)) - 1)


def comp_stats(d: pd.DataFrame, f: pd.DataFrame) -> dict:
    comp = d["compaction"].to_numpy(bool)
    inn = d["in_tokens"].to_numpy(float)
    prev = np.roll(inn, 1)
    return {"share_of_sessions": float((f["compactions"] > 0).mean()), "events": int(comp.sum()),
            "median_drop": float(np.median(1 - inn[comp] / prev[comp])) if comp.any() else None,
            "pre_prompt_q10_50_90": [float(v) for v in np.quantile(prev[comp], [.1, .5, .9])] if comp.any() else None}


def copilot_trigger_bands(d: pd.DataFrame) -> dict:
    """Trigger utilization on Copilot-Azure with each (anonymous) model's window taken as the
    smallest nominal size >= the 99.9th percentile of its prompts."""
    inn = d["in_tokens"].to_numpy(float)
    model = d["model"].to_numpy()
    win = pd.Series(inn).groupby(model).quantile(0.999)
    win = win.map(lambda v: float(NOMINAL[min(np.searchsorted(NOMINAL, v), len(NOMINAL) - 1)]))
    comp = d["compaction"].to_numpy(bool)
    u = np.roll(inn, 1)[comp] / win.reindex(model[comp]).to_numpy()
    bands = ((0, .4), (.4, .58), (.58, .74), (.74, .9), (.9, 1.1), (1.1, 99))
    return {"n": int(comp.sum()), "u_q10_50_90": [float(v) for v in np.quantile(u, [.1, .5, .9])],
            "share_by_u_band": {f"{a:.2f}-{b:.2f}": float(((u >= a) & (u < b)).mean()) for a, b in bands}}


def main(n_copilot: int = 4000, seed: int = 0):
    res = {}
    df = load("tracelab")
    d = phi.prep(df)
    models = {"pooled_ar": fit_calls(df, design="pooled", ar=True),
              "pooled_iid": fit_calls(df, design="pooled", ar=False),
              "knn": fit_calls(df, design="knn", loo=True)}
    kept = models["pooled_ar"]
    kept.to_yaml(ROOT / "agentgen" / "sessions" / "calls_model.yaml")
    f = kept.train_features
    res["tracelab_real"] = {"lag1_residual": lag1(d), "compaction": comp_stats(d, f)}
    tl_real = turn_lengths(d)
    for name, m in models.items():
        for mode in ("auto", "hazard"):
            if mode == "hazard" and name == "pooled_iid":
                continue
            g = to_unified(generate_from_rows(m, f, np.random.default_rng(seed), mode), validate=False)
            gd = phi.prep(g)
            gf = phi.session_features(gd, prepared=gd).set_index("session_id").loc[[f"w3-{i}" for i in range(len(f))]].reset_index()
            r = {"lag1_residual": lag1(gd), "compaction": comp_stats(gd, gf)}
            if mode == "auto":
                r["realization"] = realization(f, gf)
                r["turn_length_ks"] = float(ks_2samp(tl_real, turn_lengths(gd)).statistic)
                r["turn_length_q50_90_99"] = {"real": [float(v) for v in np.quantile(tl_real, [.5, .9, .99])],
                                              "generated": [float(v) for v in np.quantile(turn_lengths(gd), [.5, .9, .99])]}
            res[f"tracelab_{name}_{mode}"] = r
            print(name, mode, json.dumps(r["lag1_residual"]), json.dumps(r["compaction"]), flush=True)
    # ---- Copilot-Azure, out of population
    cp = load("copilot_azure_sample")
    cd = phi.prep(cp)
    cf = phi.session_features(cd, prepared=cd)
    res["copilot_real"] = {"compaction": comp_stats(cd, cf), "trigger_utilization": copilot_trigger_bands(cd),
                           "published": {"share_of_sessions": 0.078, "median_drop": 0.73,
                                         "trigger_clusters_u": [0.5, 0.66, 0.8, 1.0]}}
    pick = np.random.default_rng(seed).choice(len(cf), n_copilot, replace=False)
    sub = cf.iloc[pick].reset_index(drop=True)
    res["copilot_real"]["subsample_share_of_sessions"] = float((sub["compactions"] > 0).mean())
    for name in ("pooled_ar", "knn"):
        g = to_unified(generate_from_rows(models[name], sub, np.random.default_rng(seed), "hazard"), validate=False)
        gd = phi.prep(g)
        gf = phi.session_features(gd, prepared=gd)
        res[f"copilot_{name}_hazard"] = {"compaction": comp_stats(gd, gf)}
        print("copilot", name, json.dumps(res[f"copilot_{name}_hazard"]), flush=True)
    print("copilot real", json.dumps(res["copilot_real"]))
    out = OUT / "calls"
    out.mkdir(parents=True, exist_ok=True)
    (out / "validate.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", out / "validate.json")


if __name__ == "__main__":
    main()
