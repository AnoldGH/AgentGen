"""Section 2 end-to-end: fit best-case ServeGen, generate, augment, compare, plot.

Two steps, so several traces can be run independently and rendered together:

  python -m experiments.s2.make_all run --source tracelab --primary user \
         --clients user,aggregate --cache-days 1
  python -m experiments.s2.make_all run --source copilot_azure_sample --primary aggregate \
         --clients aggregate --t-range 2026-06-01,2026-06-08 --cache-days 1
  python -m experiments.s2.make_all render --sources tracelab,copilot_azure_sample
  # pipeline test (never touches report/):
  python -m experiments.s2.make_all run --synthetic && \
  python -m experiments.s2.make_all render --sources synthetic --no-report

`run` writes experiments/s2/out/<tag>/{R.pkl, results.json, log}.  `render` writes
report/figs/s2_{fit,cache,structure,closed_loop}.pdf, report/tables/s2_matched.tex and
report/tables/s2_numbers.tex (macros used by sections/s2_main.tex; suffix T = first
source, C = second source).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.s2 import augment, closed_loop, servegen_fit
from experiments.s2.common import (OUT_DIR, REPORT_DIR, ROOT, SERVEGEN_COMMIT,
                                   USING_FALLBACK_CACHESIM, active_sessions, add_session_fields,
                                   frac_growing, lag1_autocorr_within_session, simulate,
                                   token_hit_ratio, window_rate_cv)

TTLS = [30, 60, 120, 300, 600, 1800, 3600, np.inf]
POS_BINS = [0, 1, 2, 5, 10, 20, 50, 10**9]
POS_LABELS = ["0", "1", "2-4", "5-9", "10-19", "20-49", "50+"]
GAP_BINS = [-np.inf, 1, 10, 60, 300, 1800, np.inf]
GAP_LABELS = ["<1s", "1-10s", "10-60s", "1-5m", "5-30m", ">30m"]
AUGS = ["a_unique", "b_random", "c_conv", "c_conv_sgitt", "d_oracle"]
AUG_LABEL = {"a_unique": "SG (a) unique", "b_random": "SG (b) random",
             "c_conv": "SG (c) conv.-aware", "c_conv_sgitt": "SG (c') SG ITT",
             "d_oracle": "SG (d) oracle"}
SOURCE_LABEL = {"tracelab": "TraceLab", "copilot_azure_sample": "Copilot-Azure",
                "copilot_azure": "Copilot-Azure", "synthetic": "synthetic"}
# reference categorical palette (dataviz skill, light mode), fixed order; real = ink
INK = "#222222"
DEPLOYED = "#8a8a8a"
PAL = {"a_unique": "#2a78d6", "b_random": "#eb6834", "c_conv": "#1baf7a",
       "c_conv_sgitt": "#eda100", "d_oracle": "#e87ba4"}
LS = {"a_unique": ":", "b_random": "--", "c_conv": "-.", "c_conv_sgitt": (0, (3, 1, 1, 1)),
      "d_oracle": (0, (5, 2))}
SG_AUGS = ["b_random", "c_conv", "d_oracle"]

# Tolerances for "matched" (stated in the table caption).
TOL = dict(rate_mape=0.10, rate_corr=0.90, cv_rel=0.15, len_ks=0.05, rho_abs=0.10,
           hit_abs=0.05, curve_abs=0.10, ac_abs=0.10, conc_rel=0.15, wait_rel=0.25,
           stretch_rel=0.10)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_real(source: str | None, synthetic: bool, t_range: str | None) -> pd.DataFrame:
    if synthetic:
        from experiments.s2.synth import make_synthetic
        d = make_synthetic(n_users=60, days=2.0, sessions_per_user_day=6, seed=7, with_hash_ids=False)
        rng = np.random.default_rng(0)
        d["latency_s"] = 2e-4 * d["new_tokens"].astype(float) + 0.02 * d["out_tokens"] * rng.uniform(0.5, 1.5, len(d))
        d["cached_tokens_reported"] = (d["in_tokens"] - d["new_tokens"]).clip(lower=0)
        return d
    p = ROOT / "data" / "processed" / f"{source}.parquet"
    cols = ["source", "client_id", "session_id", "parent_session_id", "req_idx", "turn_idx", "kind",
            "t_abs", "t_rel", "in_tokens", "new_tokens", "cached_tokens_reported", "out_tokens",
            "hash_ids", "block_size", "gap_before_s", "latency_s"]
    import pyarrow.parquet as pq
    have = pq.read_schema(p).names
    df = pd.read_parquet(p, columns=[c for c in cols if c in have])
    df = df[df["t_abs"].notna()].copy()
    if t_range:
        a, b = [pd.Timestamp(x, tz="UTC").timestamp() for x in t_range.split(",")]
        df = df[(df["t_abs"] >= a) & (df["t_abs"] < b)].copy()
    return df


def busiest_slice(df: pd.DataFrame, days: float | None):
    if not days:
        return float(df["t_abs"].min()), float(df["t_abs"].max()) + 1
    w = days * 86400
    t = np.sort(df["t_abs"].to_numpy(float))
    j = np.searchsorted(t, t + w)
    i = int(np.argmax(j - np.arange(len(t))))
    return float(t[i]), float(t[i] + w)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def _start_gap(df):
    d = df.sort_values(["session_id", "t_abs"], kind="stable")
    return (d["t_abs"].astype(float) - d.groupby("session_id")["t_abs"].shift(1).astype(float)).reindex(df.index)


def _curves(df, hit_col, keep, gap_all):
    d = df[keep]
    pos = pd.cut(d["req_idx"].astype(float), POS_BINS, right=False, labels=POS_LABELS)
    g = d.groupby(pos, observed=False)
    by_pos = (g[hit_col].sum() / g["in_tokens"].sum()).reindex(POS_LABELS).tolist()
    gb = pd.cut(gap_all[keep], GAP_BINS, labels=GAP_LABELS)
    g = d.groupby(gb, observed=False)
    by_gap = (g[hit_col].sum() / g["in_tokens"].sum()).reindex(GAP_LABELS).tolist()
    share = (g.size() / gap_all[keep].notna().sum()).reindex(GAP_LABELS).tolist()
    return by_pos, by_gap, share


def cache_metrics(df: pd.DataFrame, lo: float = -np.inf, real: bool = False) -> dict:
    """Simulate on all of df (incl. warm-up), report on requests with t_abs >= lo.

    TTL age is measured from the previous request's START (refresh="start") for every
    workload, because ServeGen output has no completion times.  For real traces we
    also report the validated idle-gap TTL (refresh="end") and the deployed cache's
    reported hits (`cached_tokens_reported`)."""
    df = df.copy()
    out = {}
    synth = "logical" if df["hash_ids"].isna().all() else None
    keep = df["t_abs"].to_numpy(float) >= lo
    sim_inf = simulate(df, mode="infinite", scope="session", synth=synth)
    df["hit_tokens"] = sim_inf["hit_tokens"].to_numpy()
    out["hit_inf"] = token_hit_ratio(df[keep], sim_inf[keep])
    out["ttl"] = {"inf": out["hit_inf"]}
    for ttl in TTLS[:-1]:
        s = simulate(df, mode="ttl", ttl_s=float(ttl), scope="session", synth=synth)
        out["ttl"][str(int(ttl))] = token_hit_ratio(df[keep], s[keep])
    gap_all = _start_gap(df)
    out["by_pos"], out["by_gap"], out["by_gap_share"] = _curves(df, "hit_tokens", keep, gap_all)
    if real:
        from agentgen import cachesim as core
        s = core.simulate(df, mode="ttl", ttl_s=300.0, scope="session", synth=synth, refresh="end")
        out["ttl300_refresh_end"] = token_hit_ratio(df[keep], s[keep])
        if df["cached_tokens_reported"].notna().mean() > 0.9:
            df["rep_tokens"] = np.minimum(df["cached_tokens_reported"].astype(float).fillna(0),
                                          df["in_tokens"].astype(float))
            out["deployed"] = float(df.loc[keep, "rep_tokens"].sum() / df.loc[keep, "in_tokens"].sum())
            out["dep_by_pos"], out["dep_by_gap"], _ = _curves(df, "rep_tokens", keep, gap_all)
    out["_hit_tokens"] = df["hit_tokens"]
    return out


def structure_metrics(df: pd.DataFrame, grid: np.ndarray) -> dict:
    per = df.groupby("session_id").size()
    act = active_sessions(df, grid)
    d = df.sort_values(["session_id", "t_abs"])
    dx = d["in_tokens"].astype(float).diff()[d["session_id"].eq(d["session_id"].shift(1))]
    return dict(lag1=lag1_autocorr_within_session(df), frac_grow=frac_growing(df),
                delta_in_median=float(dx.median()) if len(dx) else np.nan,
                req_per_sess_median=float(per.median()), n_sessions=int(len(per)),
                active_mean=float(act.mean()), active_peak=int(act.max()), _active=act, _dx=dx)


# ---------------------------------------------------------------------------
# run one source
# ---------------------------------------------------------------------------
def run(a):
    tag = "synthetic" if a.synthetic else a.source
    outdir = OUT_DIR / tag
    outdir.mkdir(parents=True, exist_ok=True)
    real = load_real(a.source, a.synthetic, a.t_range)
    has_users = real["client_id"].notna().any()
    clients = [c for c in a.clients.split(",") if has_users or c != "user"]
    primary = a.primary if (has_users or a.primary != "user") else "aggregate"
    log(f"{tag}: {len(real)} req, {real.session_id.nunique()} sessions, "
        f"{real.client_id.nunique()} clients; fits={clients}, primary={primary}")
    R = {"meta": dict(source=tag, label=SOURCE_LABEL.get(tag, tag), n_real=int(len(real)),
                      n_sessions=int(real.session_id.nunique()),
                      n_clients_user=int(real.client_id.nunique()), primary=primary,
                      servegen_commit=SERVEGEN_COMMIT, fallback_cachesim=USING_FALLBACK_CACHESIM,
                      t_range=a.t_range, days=float((real.t_abs.max() - real.t_abs.min()) / 86400))}

    # 1. fit + generate --------------------------------------------------------
    R["fairness"], gens = {}, {}
    for ck in clients:
        t = time.time()
        m = servegen_fit.fit(real, ck)
        gen = servegen_fit.generate(m, seed=a.seed, label_clients=(ck == "user"))
        gens[ck] = gen
        R["fairness"][ck] = servegen_fit.fairness_report(real, gen)
        R["fairness"][ck]["pattern_share_weibull"] = float((m.fit_log["chosen"] == "Weibull").mean())
        R["fairness"][ck]["n_clients"] = len(m.trace)
        log(f"fit client={ck}: {len(m.trace)} clients, gen {len(gen)} req ({time.time() - t:.0f}s)",
            {k: round(v, 3) for k, v in R["fairness"][ck].items() if isinstance(v, float)})
    gen = gens[primary]
    t0 = float(real.t_abs.min()); dur = float(real.t_abs.max() - t0 + 1)
    rr, cr = window_rate_cv(real.t_abs.to_numpy(float), 600, t0, dur)
    rg, cg = window_rate_cv(gen.t_abs.to_numpy(float), 600, t0, dur)
    R["_fit_series"] = dict(t0=t0, rate_real=rr, rate_gen=rg, cv_real=cr, cv_gen=cg,
                            in_tokens_real=real.in_tokens.to_numpy(float), in_tokens_gen=gen.in_tokens.to_numpy(float),
                            out_tokens_real=real.out_tokens.to_numpy(float), out_tokens_gen=gen.out_tokens.to_numpy(float))
    wr = servegen_fit.within_window_rank_corr(gen)
    R["quirk"] = dict(within_window_rho=wr["rho"].to_numpy() if len(wr) else np.array([]),
                      within_window_rho_median=float(wr["rho"].median()) if len(wr) else np.nan,
                      n_windows=int(len(wr)), rho_real=R["fairness"][primary]["spearman_in_out_real"],
                      rho_gen=R["fairness"][primary]["spearman_in_out_gen"])

    # 2. slice + augment -------------------------------------------------------
    # Same wall-clock window [lo, hi) for real and ServeGen.  The preceding warm-up is
    # simulated (cache state, sessions in progress) but excluded from all metrics.
    # Busiest day counted over rows with a usable recorded latency (> 0.1 s): on some
    # TraceLab days (Codex-heavy) latency_s is 0 for most rounds, which would leave the
    # closed-loop service times undefined.
    valid = real[real["latency_s"] > 0.1] if "latency_s" in real else real
    lo, hi = busiest_slice(valid if len(valid) > 0.5 * len(real) else real, a.cache_days)
    warm = a.warmup_h * 3600 if a.cache_days else 0.0
    R["meta"]["cache_slice"] = ("full trace" if not a.cache_days else
                                f"busiest {a.cache_days:g}-day window ({a.warmup_h:g}\\,h warm-up)")
    R["meta"]["slice_start"] = str(pd.Timestamp(lo, unit="s"))
    rs = add_session_fields(real[(real.t_abs >= lo - warm) & (real.t_abs < hi)].copy())
    gs = gen[(gen.t_abs >= lo - warm) & (gen.t_abs < hi)].copy()
    st = augment.real_stats(rs[rs.t_abs >= lo])
    R["meta"]["slice_n_real"] = int((rs.t_abs >= lo).sum())
    R["meta"]["slice_n_gen"] = int((gs.t_abs >= lo).sum())
    log(f"slice from {R['meta']['slice_start']}: real {R['meta']['slice_n_real']} req, SG "
        f"{R['meta']['slice_n_gen']} req (+warm-up {int((rs.t_abs < lo).sum())}/{int((gs.t_abs < lo).sum())}); K={st['K']}")
    W = {"real": rs}
    for nm in AUGS:
        W[nm] = augment.AUGMENTATIONS[nm](gs, st, seed=a.seed)

    # 3. cache + structure -----------------------------------------------------
    grid = np.arange(lo, min(hi, rs.t_abs.max()), 600.0)
    R["_grid_h"] = (grid - lo) / 3600
    R["cache"], R["structure"] = {}, {}
    for nm, d in W.items():
        t = time.time()
        R["cache"][nm] = cache_metrics(d, lo, real=(nm == "real"))
        W[nm] = d.assign(hit_tokens=R["cache"][nm].pop("_hit_tokens").to_numpy())[d.t_abs >= lo]
        R["structure"][nm] = structure_metrics(W[nm], grid)
        c = R["cache"][nm]
        log(f"{nm}: hit_inf={c['hit_inf']:.3f} ttl5m={c['ttl']['300']:.3f} "
            + (f"ttl5m_end={c['ttl300_refresh_end']:.3f} deployed={c.get('deployed', np.nan):.3f} " if nm == "real" else "")
            + f"lag1={R['structure'][nm]['lag1']:.3f} grow={R['structure'][nm]['frac_grow']:.3f} "
            f"act={R['structure'][nm]['active_mean']:.1f} ({time.time() - t:.0f}s)")

    # 4. closed loop -----------------------------------------------------------
    # 1x service = the request's recorded latency (real); ServeGen requests draw i.i.d.
    # from the same empirical latency distribution.  Idle gap = core's END->START gap.
    rng = np.random.default_rng(a.seed)
    lat = W["real"]["latency_s"].astype(float) if "latency_s" in W["real"] else pd.Series(np.nan, index=W["real"].index)
    med = float(np.nanmedian(lat)) if lat.notna().any() else 5.0
    s_real = lat.fillna(med).clip(lower=0.0).to_numpy()  # zero-latency rounds exist (TraceLab)
    s_sg = rng.choice(s_real, size=len(W["c_conv"]))
    R["meta"]["latency_median"] = med
    gm = "end_to_start" if W["real"]["gap_before_s"].notna().mean() > 0.5 else "iat_minus_service"
    R["meta"]["gap_mode"] = gm
    dr = closed_loop.prepare(W["real"], gap_mode=gm, service=s_real)
    ds = closed_loop.prepare(W["c_conv"], service=s_sg)
    c = closed_loop.calibrate_workers(dr, a.rho0)
    R["meta"]["workers"] = c
    cl = closed_loop.sweep({"real, closed-loop": (dr, "closed"), "real, open-loop replay": (dr, "open"),
                            "ServeGen-fit (c), open-loop": (ds, "open")}, c)
    R["closed_loop"] = cl.to_dict("records")
    log("closed loop:\n" + cl[["workload", "slow", "wait_mean", "wait_p99", "stretch_wmean", "inflight_peak",
                               "dep_violation"]].round(3).to_string())

    pickle.dump(R, open(outdir / "R.pkl", "wb"))
    json.dump(_clean(R), open(outdir / "results.json", "w"), indent=1)
    log(f"wrote {outdir / 'R.pkl'}")
    return R


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_") and k != "within_window_rho"}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "lines.linewidth": 1.4, "legend.frameon": False, "pdf.fonttype": 42})
    return plt


def plot_all(Rs, figdir: Path):
    plt = _style()
    figdir.mkdir(parents=True, exist_ok=True)
    sg = "#2a78d6"
    R0 = Rs[0]

    # --- Fig 1: fit fairness (first source) ------------------------------------
    f, ax = plt.subplots(1, 4, figsize=(7.2, 1.8))
    F = R0["_fit_series"]
    rr, rg = F["rate_real"], F["rate_gen"]
    # show the busiest week (the full span is up to 10 months)
    wk = 7 * 144
    s = int(np.argmax(np.convolve(rr, np.ones(min(wk, len(rr))), "valid"))) if len(rr) > wk else 0
    sl = slice(s, s + wk)
    th = np.arange(len(rr[sl])) * 600 / 86400
    ax[0].plot(th, rr[sl] * 60, color=INK, lw=1.0, label="real")
    ax[0].plot(th, rg[sl] * 60, color=sg, ls="--", lw=1.0, label="ServeGen-fit")
    ax[0].set_xlabel("day (busiest week)"); ax[0].set_ylabel("req/min, 600 s windows")
    ax[0].legend(fontsize=8)
    for v, c, ls in [(F["cv_real"], INK, "-"), (F["cv_gen"], sg, "--")]:
        v = np.sort(v[~np.isnan(v)])
        ax[1].plot(v, np.arange(1, len(v) + 1) / len(v), color=c, ls=ls)
    ax[1].set_xlabel("IAT CV per 600 s window"); ax[1].set_ylabel("CDF"); ax[1].set_xlim(0, 5)
    for i, col in [(2, "in_tokens"), (3, "out_tokens")]:
        for v, c, ls in [(F[col + "_real"], INK, "-"), (F[col + "_gen"], sg, "--")]:
            v = np.sort(v)
            ax[i].plot(v, np.arange(1, len(v) + 1) / len(v), color=c, ls=ls)
        ax[i].set_xscale("log"); ax[i].set_xlabel(col.replace("_", " ")); ax[i].set_ylabel("CDF")
    f.tight_layout(); f.savefig(figdir / "s2_fit.pdf"); plt.close(f)

    # --- Fig 2: cache (one row per source) ------------------------------------
    H = 1.5 * len(Rs) + 0.75
    f, axs = plt.subplots(len(Rs), 3, figsize=(6.5, H), squeeze=False)
    xt = [str(int(t)) if not np.isinf(t) else "inf" for t in TTLS]
    xlab = ["30s", "1m", "2m", "5m", "10m", "30m", "1h", "inf"]
    for r, R in enumerate(Rs):
        ax = axs[r]
        for nm in ["real"] + AUGS:
            c = R["cache"][nm]
            kw = dict(color=INK, lw=2.0) if nm == "real" else dict(color=PAL[nm], ls=LS[nm])
            lab = "real (sim.)" if nm == "real" else AUG_LABEL[nm]
            ax[0].plot(range(len(xt)), [c["ttl"][x] for x in xt], marker="o", ms=2.5, label=lab, **kw)
            ax[1].plot(range(len(POS_LABELS)), c["by_pos"], marker="o", ms=2.5, **kw)
            ax[2].plot(range(len(GAP_LABELS)), c["by_gap"], marker="o", ms=2.5, **kw)
        c = R["cache"]["real"]
        if "deployed" in c:
            ax[0].axhline(c["deployed"], color=DEPLOYED, lw=1.0, ls=(0, (1, 1)), label="real (deployed)")
            ax[1].plot(range(len(POS_LABELS)), c["dep_by_pos"], color=DEPLOYED, lw=1.0, ls=(0, (1, 1)), marker="s", ms=2)
            ax[2].plot(range(len(GAP_LABELS)), c["dep_by_gap"], color=DEPLOYED, lw=1.0, ls=(0, (1, 1)), marker="s", ms=2)
        last = r == len(Rs) - 1
        ax[0].set_xticks(range(len(xt)), xlab if last else [""] * len(xt), rotation=45)
        ax[1].set_xticks(range(len(POS_LABELS)), POS_LABELS if last else [""] * len(POS_LABELS), rotation=45)
        ax[2].set_xticks(range(len(GAP_LABELS)), GAP_LABELS if last else [""] * len(GAP_LABELS), rotation=45)
        if last:
            ax[0].set_xlabel("TTL (arrival clock)")
            ax[1].set_xlabel("position in session")
            ax[2].set_xlabel("time since prev. request")
        ax[0].set_ylabel(f"{R['meta']['label']}\nhit ratio")
        for a_ in ax:
            a_.set_ylim(-0.03, 1.03)
    h, l = axs[0][0].get_legend_handles_labels()
    f.legend(h, l, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.0),
             columnspacing=1.0, handlelength=2.2)
    f.tight_layout(rect=(0, 0, 1, 1 - 0.62 / H))
    f.savefig(figdir / "s2_cache.pdf"); plt.close(f)

    # --- Fig 3: structure (first source) ---------------------------------------
    f, ax = plt.subplots(1, 3, figsize=(7.2, 1.9))
    S = R0["structure"]
    for nm in ["real"] + SG_AUGS:
        s_ = S[nm]
        kw = dict(color=INK, lw=2.0) if nm == "real" else dict(color=PAL[nm], ls=LS[nm])
        lab = "real" if nm == "real" else AUG_LABEL[nm]
        dx = np.sort(s_["_dx"].to_numpy())
        if len(dx):
            ax[0].plot(dx, np.arange(1, len(dx) + 1) / len(dx), label=lab, **kw)
        sm = pd.Series(s_["_active"]).rolling(6, min_periods=1).mean().to_numpy()
        ax[1].plot(R0["_grid_h"], sm, **kw)
    ax[0].set_xscale("symlog", linthresh=1000)
    ax[0].set_xticks([-1e5, 0, 1e5], [r"$-10^5$", "0", r"$10^5$"])
    ax[0].set_xlabel(r"$\Delta$ input tokens (next $-$ prev)"); ax[0].set_ylabel("CDF")
    ax[0].axvline(0, color="#999999", lw=0.6)
    ax[1].set_xlabel("hour of busiest day"); ax[1].set_ylabel("active sessions")
    q = R0["quirk"]
    ax[2].hist(q["within_window_rho"], bins=np.linspace(-1, 1, 41), color=sg, edgecolor="white", lw=0.5)
    ax[2].axvline(q["rho_real"], color=INK, lw=1.5)
    ax[2].text(q["rho_real"], ax[2].get_ylim()[1] * 0.9, " real (pooled)", fontsize=8)
    ax[2].set_xlabel(r"SG Spearman(in,out) per window"); ax[2].set_ylabel("# client-windows")
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=8,
             bbox_to_anchor=(0.5, 1.02))
    f.tight_layout(rect=(0, 0, 1, 0.88), w_pad=2.0); f.savefig(figdir / "s2_structure.pdf"); plt.close(f)

    # --- Fig 4: closed loop (all sources) --------------------------------------
    from matplotlib.lines import Line2D
    f, ax = plt.subplots(1, 2, figsize=(6.5, 2.35))
    col = {"real, closed-loop": INK, "real, open-loop replay": "#eb6834", "ServeGen-fit (c), open-loop": sg}
    nice = {"real, closed-loop": "real, closed loop", "real, open-loop replay": "real, open-loop replay",
            "ServeGen-fit (c), open-loop": "ServeGen-fit (c), open loop"}
    mk = ["o", "^"]
    for k, R in enumerate(Rs):
        C = pd.DataFrame(R["closed_loop"])
        for nm, g in C.groupby("workload", sort=False):
            kw = dict(color=col[nm], marker=mk[k % 2], ms=3.5, ls="-" if k == 0 else "--",
                      lw=2.0 if nm.startswith("real, closed") else 1.3)
            ax[0].plot(g["slow"], g["wait_p99"].clip(lower=1e-2), **kw)
            ax[1].plot(g["slow"], g["dep_violation"], **kw)
    ax[0].set_yscale("log"); ax[0].set_ylabel("P99 queueing delay (s)")
    ax[1].set_ylabel("frac. issued before\nprev. response"); ax[1].set_ylim(-0.03, 1.03)
    for a_ in ax:
        a_.set_xlabel("load factor (service-time multiplier)")
    hs = [Line2D([], [], color=c, lw=2) for c in col.values()]
    hs += [Line2D([], [], color="#666666", ls="-" if k == 0 else "--", marker=mk[k % 2])
           for k in range(len(Rs))]
    ls_ = list(nice.values()) + [R["meta"]["label"] for R in Rs]
    f.legend(hs, ls_, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.01))
    f.tight_layout(rect=(0, 0, 1, 0.78)); f.savefig(figdir / "s2_closed_loop.pdf"); plt.close(f)


def fmt(x, nd=2, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{100 * x:.0f}\\%" if pct else f"{x:.{nd}f}"


YES = r"\textcolor{green!50!black}{$\surd$}"
NO = r"\textcolor{red}{$\times$}"
ORACLE = r"\textcolor{orange!80!black}{($\surd$)}"  # matched only by the oracle (d)
REALIZABLE = ["b_random", "c_conv"]  # augmentations ServeGen could plausibly ship


def _rows(R):
    """Ordered list of (group, metric, real, sg, ok) for one source."""
    pr = R["meta"]["primary"]
    fr = R["fairness"][pr]
    rows = []
    add = lambda g, m, r, s, ok: rows.append((g, m, r, s, ok))  # noqa: E731
    add("Arrivals", "rate per 600 s window: MAPE / corr.", "", f"{fmt(fr['rate_window_mape'], pct=True)} / {fmt(fr['rate_window_corr'])}",
        fr["rate_window_mape"] <= TOL["rate_mape"] and fr["rate_window_corr"] >= TOL["rate_corr"])
    fits = R["fairness"]
    cvr = fr["cv_window_median_real"]
    add("Arrivals", "IAT CV per window, median", fmt(cvr),
        " / ".join(f"{fmt(fits[k]['cv_window_median_gen'])}{k[0]}" for k in fits),
        min(abs(fits[k]["cv_window_median_gen"] - cvr) for k in fits) <= TOL["cv_rel"] * cvr)
    for col, lab in [("in_tokens", "input"), ("out_tokens", "output")]:
        add("Lengths", f"{lab} tokens: median (KS)", fmt(fr[f"{col}_median_real"], 0),
            f"{fmt(fr[f'{col}_median_gen'], 0)} ({fmt(fr[f'{col}_ks'], 3)})", fr[f"{col}_ks"] <= TOL["len_ks"])
    C, cr = R["cache"], R["cache"]["real"]

    def trip(f, nd=2):
        return "/".join(fmt(f(C[a]), nd) for a in SG_AUGS)

    def status(errs: dict, tol):
        """True if a realizable augmentation (b, c) is within tol; "oracle" if only the
        oracle (d) is; False otherwise."""
        if min(errs[a] for a in REALIZABLE) <= tol:
            return True
        return "oracle" if errs["d_oracle"] <= tol else False
    add("Cache", "hit ratio, infinite cache", fmt(cr["hit_inf"]), trip(lambda c: c["hit_inf"]),
        status({a: abs(C[a]["hit_inf"] - cr["hit_inf"]) for a in SG_AUGS}, TOL["hit_abs"]))
    add("Cache", "hit ratio, TTL 5 min", fmt(cr["ttl"]["300"]), trip(lambda c: c["ttl"]["300"]),
        status({a: abs(C[a]["ttl"]["300"] - cr["ttl"]["300"]) for a in SG_AUGS}, TOL["hit_abs"]))

    def cerr(a, key):
        x, y = np.array(C[a][key], float), np.array(cr[key], float)
        m = ~np.isnan(x) & ~np.isnan(y)
        return float(np.max(np.abs(x[m] - y[m]))) if m.any() else np.nan
    for key, lab in [("by_pos", "hit by position: max abs. err."), ("by_gap", "hit vs. gap: max abs. err.")]:
        e = {a: cerr(a, key) for a in SG_AUGS}
        add("Cache", lab, "", "/".join(fmt(e[a]) for a in SG_AUGS), status(e, TOL["curve_abs"]))
    S, sr = R["structure"], R["structure"]["real"]

    def trip_s(k, nd=2):
        return "/".join(fmt(S[a][k], nd) for a in SG_AUGS)

    def serr(k):
        return {a: abs(S[a][k] - sr[k]) for a in SG_AUGS}
    add("Dependency", "lag-1 autocorr. of input in session", fmt(sr["lag1"]), trip_s("lag1"),
        status(serr("lag1"), TOL["ac_abs"]))
    add("Dependency", "frac. steps with non-shrinking input", fmt(sr["frac_grow"]), trip_s("frac_grow"),
        status(serr("frac_grow"), TOL["ac_abs"]))
    add("Concurrency", "active sessions: mean", fmt(sr["active_mean"], 1), trip_s("active_mean", 1),
        status(serr("active_mean"), TOL["conc_rel"] * sr["active_mean"]))
    add("Concurrency", "active sessions: peak", str(sr["active_peak"]), "/".join(str(S[a]["active_peak"]) for a in SG_AUGS),
        status(serr("active_peak"), TOL["conc_rel"] * sr["active_peak"]))
    CL = pd.DataFrame(R["closed_loop"])
    s2 = CL[CL["slow"] == 2.0].set_index("workload")
    rc, so = s2.loc["real, closed-loop"], s2.loc["ServeGen-fit (c), open-loop"]
    add("Closed loop", "P99 queueing at 2x load (s)", fmt(rc["wait_p99"], 1), fmt(so["wait_p99"], 1),
        abs(so["wait_p99"] - rc["wait_p99"]) <= TOL["wait_rel"] * max(rc["wait_p99"], 1.0))
    add("Closed loop", "session stretch at 2x load", fmt(rc["stretch_wmean"]), fmt(so["stretch_wmean"]),
        abs(so["stretch_wmean"] - rc["stretch_wmean"]) <= TOL["stretch_rel"] * rc["stretch_wmean"])
    add("Closed loop", "issued before prev. response (2x)", fmt(rc["dep_violation"], pct=True),
        fmt(so["dep_violation"], pct=True), so["dep_violation"] <= 0.01)
    return rows


def matched_table(Rs) -> tuple[str, list]:
    per = [_rows(R) for R in Rs]
    ncol = 1 + 3 * len(Rs)
    hdr1 = " & ".join([""] + [rf"\multicolumn{{3}}{{c}}{{{R['meta']['label']}}}" for R in Rs])
    cm = " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(Rs)))
    hdr2 = " & ".join(["Metric"] + ["Real", "ServeGen-fit", ""] * len(Rs))
    lines = [r"\begin{tabular}{l" + "rrc" * len(Rs) + "}", r"\toprule", hdr1 + r" \\", cm, hdr2 + r" \\", r"\midrule"]
    last = None
    flat = []
    for i in range(len(per[0])):
        g, m = per[0][i][0], per[0][i][1]
        if last is not None and g != last:
            lines.append(r"\addlinespace[2pt]")
        last = g
        cells = [m]
        for k in range(len(Rs)):
            _, _, r, s, ok = per[k][i]
            cells += [r, s, ORACLE if ok == "oracle" else (YES if ok else NO)]
            flat.append(dict(source=Rs[k]["meta"]["source"], group=g, metric=m, real=r, sg=s,
                             ok=("oracle" if ok == "oracle" else bool(ok))))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _ = ncol
    return "\n".join(lines) + "\n", flat


def number_macros(Rs) -> str:
    m = {"sgCachesimImpl": "local fallback" if USING_FALLBACK_CACHESIM else r"\texttt{agentgen.cachesim}"}
    for R, sfx in zip(Rs, "TC"):
        pr = R["meta"]["primary"]
        fr, C, S, M = R["fairness"][pr], R["cache"], R["structure"], R["meta"]
        CL = pd.DataFrame(R["closed_loop"]).set_index(["workload", "slow"])
        fa = R["fairness"].get("aggregate", fr)
        g = lambda w, s, k: CL.loc[(w, s), k]  # noqa: E731
        RC, RO, SO = "real, closed-loop", "real, open-loop replay", "ServeGen-fit (c), open-loop"
        mm = {
            "Label": M["label"], "Nreal": f"{M['n_real']:,}", "Nsess": f"{M['n_sessions']:,}",
            "Nclients": str(M["n_clients_user"]), "Days": f"{M['days']:.0f}",
            "SliceN": f"{M['slice_n_real']:,}", "SliceNgen": f"{M['slice_n_gen']:,}",
            "Slice": M["cache_slice"],
            "SliceDate": (lambda ts: f"{ts:%b} {ts.day}")(pd.Timestamp(M["slice_start"])), "Workers": str(M["workers"]), "LatMed": fmt(M["latency_median"], 1),
            "RateMape": fmt(fr["rate_window_mape"], pct=True), "RateCorr": fmt(fr["rate_window_corr"]),
            "CvReal": fmt(fr["cv_window_median_real"]), "CvGen": fmt(fr["cv_window_median_gen"]),
            "CvGenAgg": fmt(fa["cv_window_median_gen"]),
            "InKs": fmt(fr["in_tokens_ks"], 3), "OutKs": fmt(fr["out_tokens_ks"], 3),
            "RhoReal": fmt(fr["spearman_in_out_real"]), "RhoGen": fmt(fr["spearman_in_out_gen"]),
            "RhoWithin": fmt(R["quirk"]["within_window_rho_median"], 2),
            "HitReal": fmt(C["real"]["hit_inf"], pct=True), "HitDep": fmt(C["real"].get("deployed"), pct=True),
            "HitRealTtlEnd": fmt(C["real"]["ttl300_refresh_end"], pct=True),
            "HitA": fmt(C["a_unique"]["hit_inf"], pct=True), "HitB": fmt(C["b_random"]["hit_inf"], pct=True),
            "HitC": fmt(C["c_conv"]["hit_inf"], pct=True), "HitCsg": fmt(C["c_conv_sgitt"]["hit_inf"], pct=True),
            "HitD": fmt(C["d_oracle"]["hit_inf"], pct=True),
            "HitRealTtl": fmt(C["real"]["ttl"]["300"], pct=True), "HitBTtl": fmt(C["b_random"]["ttl"]["300"], pct=True),
            "HitCTtl": fmt(C["c_conv"]["ttl"]["300"], pct=True), "HitDTtl": fmt(C["d_oracle"]["ttl"]["300"], pct=True),
            "PosOneReal": fmt(C["real"]["by_pos"][1], pct=True), "PosOneC": fmt(C["c_conv"]["by_pos"][1], pct=True),
            "PosOneD": fmt(C["d_oracle"]["by_pos"][1], pct=True),
            "PosLateReal": fmt(C["real"]["by_pos"][4], pct=True), "PosLateC": fmt(C["c_conv"]["by_pos"][4], pct=True),
            "PosLateD": fmt(C["d_oracle"]["by_pos"][4], pct=True),
            "LagReal": fmt(S["real"]["lag1"]), "LagB": fmt(S["b_random"]["lag1"]), "LagC": fmt(S["c_conv"]["lag1"]),
            "LagD": fmt(S["d_oracle"]["lag1"]),
            "GrowReal": fmt(S["real"]["frac_grow"], pct=True), "GrowC": fmt(S["c_conv"]["frac_grow"], pct=True),
            "GrowD": fmt(S["d_oracle"]["frac_grow"], pct=True),
            "DxReal": fmt(S["real"]["delta_in_median"], 0), "DxC": fmt(S["c_conv"]["delta_in_median"], 0),
            "ActReal": fmt(S["real"]["active_mean"], 1), "ActPeakReal": str(S["real"]["active_peak"]),
            "ActB": fmt(S["b_random"]["active_mean"], 1), "ActC": fmt(S["c_conv"]["active_mean"], 1),
            "ActPeakC": str(S["c_conv"]["active_peak"]), "ActD": fmt(S["d_oracle"]["active_mean"], 1),
        }
        for s, w in [(1.0, "One"), (2.0, "Two"), (4.0, "Four")]:
            mm[f"WaitClosed{w}"] = fmt(g(RC, s, "wait_p99"), 1)
            mm[f"WaitRealOpen{w}"] = fmt(g(RO, s, "wait_p99"), 0)
            mm[f"WaitOpen{w}"] = fmt(g(SO, s, "wait_p99"), 0)
            mm[f"StretchClosed{w}"] = fmt(g(RC, s, "stretch_wmean"))
            mm[f"StretchOpen{w}"] = fmt(g(SO, s, "stretch_wmean"))
            mm[f"ViolOpen{w}"] = fmt(g(SO, s, "dep_violation"), pct=True)
            mm[f"ViolRealOpen{w}"] = fmt(g(RO, s, "dep_violation"), pct=True)
            mm[f"InflClosed{w}"] = str(int(g(RC, s, "inflight_peak")))
            mm[f"InflOpen{w}"] = str(int(g(SO, s, "inflight_peak")))
        m.update({f"sg{k}{sfx}": v for k, v in mm.items()})
    hdr = "% Auto-generated by experiments/s2/make_all.py render -- do not edit.\n"
    return hdr + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


def render(a):
    tags = a.sources.split(",")
    Rs = [pickle.load(open(OUT_DIR / t / "R.pkl", "rb")) for t in tags]
    for R in Rs:  # labels are LaTeX-visible; re-derive (no raw %)
        R["meta"]["label"] = SOURCE_LABEL.get(R["meta"]["source"], R["meta"]["source"])
    local = a.no_report or "synthetic" in tags
    base = OUT_DIR / "render" if local else REPORT_DIR
    figdir, tabdir = base / "figs", base / "tables"
    figdir.mkdir(parents=True, exist_ok=True); tabdir.mkdir(parents=True, exist_ok=True)
    plot_all(Rs, figdir)
    tab, flat = matched_table(Rs)
    (tabdir / "s2_matched.tex").write_text(tab, encoding="utf-8")
    (tabdir / "s2_numbers.tex").write_text(number_macros(Rs), encoding="utf-8")
    pd.DataFrame(flat).to_csv(OUT_DIR / "matched.csv", index=False)
    print(pd.DataFrame(flat).to_string())
    log(f"wrote {figdir}, {tabdir}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--source", default="tracelab")
    r.add_argument("--synthetic", action="store_true")
    r.add_argument("--t-range", default=None, help="UTC 'start,end' filter on t_abs")
    r.add_argument("--cache-days", type=float, default=None)
    r.add_argument("--warmup-h", type=float, default=24.0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--rho0", type=float, default=0.7)
    r.add_argument("--clients", default="user,aggregate")
    r.add_argument("--primary", default="user")
    q = sub.add_parser("render")
    q.add_argument("--sources", default="tracelab,copilot_azure_sample")
    q.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else render(a)


if __name__ == "__main__":
    main()
