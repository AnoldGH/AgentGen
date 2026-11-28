"""Regenerate every Section 3 table and figure with one command.

    python -m experiments.s3.make_all --source tracelab            # real data -> report/
    python -m experiments.s3.make_all --synthetic                  # pipeline test only

Real runs read data/processed/<source>.parquet and write
report/tables/s3_*.tex and report/figs/s3_*.pdf. Synthetic runs write only to
experiments/s3/out/synthetic/ by default, so synthetic numbers cannot leak into
the report. Run artefacts (results CSV, archetypes.yaml, a Mooncake sample) go to
experiments/s3/out/<source>/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from agentgen.gen.archetypes import COPILOT_TYPES, ArchetypeModel  # noqa: E402
from agentgen.gen.writers import write_mooncake  # noqa: E402

from . import ladder, scoring  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

# Validated categorical palette (dataviz reference palette, light mode), fixed order.
PAL = {"Real-test": "#0b0b0b", "R-train": "#8a8984", "G0": "#6250d6", "G1": "#2a78d6",
       "G2": "#eb6834", "G3": "#1baf7a", "G4": "#eda100", "G5": "#e87ba4"}
LS = {"Real-test": "-", "R-train": ":", "G0": (0, (1, 1)), "G1": "--", "G2": "-.",
      "G3": (0, (3, 1, 1, 1)), "G4": (0, (5, 2)), "G5": "-"}
MAIN = ["G0", "G1", "G2", "G3", "G4", "G5"]
ABL = ["G5-arch", "G5-clients", "G5-gapsplit", "G5-compact"]
LABEL = {"R-train": r"R-train (floor)", "G0": "G0 ServeGen-fit", "G1": "G1 NAIVE",
         "G2": "G2 +skeleton", "G3": "G3 +archetypes", "G4": "G4 +client skew",
         "G5": "G5 +gaps, compaction", "G5-arch": r"G5 $-$archetypes",
         "G5-clients": r"G5 $-$client skew", "G5-gapsplit": r"G5 $-$gap split",
         "G5-compact": r"G5 $-$compaction"}
COLS = [("W_in", r"$W_1$ in"), ("W_out", r"$W_1$ out"), ("W_gap", r"$W_1$ gap"),
        ("dHit_ttl_mean", r"$\Delta$hit TTL"), ("dHit_lru_mean", r"$\Delta$hit LRU"),
        ("HitGap_MAE", r"hit--gap"), ("HitPos_MAE", r"hit--pos"),
        ("DTW_active", r"DTW act."), ("dTop5_sess", r"$\Delta$top5\%s"),
        ("dTop10_user", r"$\Delta$top10\%u")]

plt.rcParams.update({"font.size": 8, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.5,
                     "axes.edgecolor": "#52514e", "legend.frameon": False, "lines.linewidth": 1.5,
                     "pdf.fonttype": 42})


# --------------------------------------------------------------------- tables
def _fmt(v, nd=3):
    if v is None:
        return r"\textcolor{red}{TBD}"
    return "--" if (isinstance(v, (float, np.floating)) and np.isnan(v)) else f"{v:.{nd}f}"


def ladder_table(res: pd.DataFrame, path: Path, n_runs: str):
    cols = [c for c, _ in COLS]
    agg = res.groupby("gen")[cols].mean()
    sd = res.groupby("gen")[cols].std()  # over all runs (splits x seeds; R-train: splits)
    gens = [g for g in MAIN if g in agg.index]
    best = {c: agg.loc[[g for g in agg.index if g != "R-train"], c].dropna().idxmin() for c in cols}
    lines = [r"\begin{table*}[t]\centering\small",
             r"\caption{Generator ladder: error vs.\ held-out TraceLab users (lower is better), mean$_{\pm\text{sd}}$ over "
             + n_runs + r" (R-train: over splits). Metrics are defined in \S\ref{sec:s3-setup}. "
             r"Bold: best generator per column.}",
             r"\label{tab:s3-ladder}", r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{l" + "r" * len(COLS) + "}", r"\toprule",
             "Generator & " + " & ".join(h for _, h in COLS) + r" \\", r"\midrule"]

    def row(g, label=None):
        cells = []
        for c in cols:
            v = agg.loc[g, c] if g in agg.index else np.nan
            e = sd.loc[g, c] if g in sd.index else np.nan
            s_ = _fmt(v)
            if s_ != "--" and not np.isnan(e):
                s_ = s_ + r"$_{\pm" + f"{e:.3f}".lstrip("0") + "}$"
            cells.append(r"\textbf{" + s_ + "}" if best.get(c) == g and g != "R-train" else s_)
        return (label or LABEL.get(g, g)) + " & " + " & ".join(cells) + r" \\"
    if "R-train" in agg.index:
        lines += [row("R-train", r"\textit{" + LABEL["R-train"] + "}"), r"\midrule"]
    if "G0" not in agg.index:
        lines.append(LABEL["G0"] + " & " + " & ".join([r"\textcolor{red}{TBD}"] * len(COLS)) + r" \\")
    lines += [row(g) for g in gens]
    abl = [g for g in ABL if g in agg.index]
    if abl:
        lines += [r"\midrule", r"\multicolumn{" + str(len(COLS) + 1) + r"}{l}{\textit{Leave-one-out ablations of G5}} \\"]
        lines += [row(g) for g in abl]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Shown in prose only (the medians round to ~1 s everywhere): kept in targets.yaml, omitted from the table.
TARGET_SKIP = {"gap_intra_p50", "gap_intra_p95"}


def targets_table(summ: dict, path: Path, extra: dict | None = None):
    tg = yaml.safe_load((HERE / "targets.yaml").read_text(encoding="utf-8"))["targets"]
    summ = {**summ, **(extra or {})}
    cols = [c for c in (extra or {})] + ["Real-test"] + [g for g in ["G1", "G2", "G3", "G4", "G5"] if g in summ]

    def val(S, key):
        if key.startswith("hit_by_pos_"):
            hp = S["hit_by_pos"]
            return float(np.nanmean(hp[2:])) if key.endswith("3plus") else float(hp[int(key[-1]) - 1])
        return S.get(key, np.nan)
    pretty = {"hit_by_pos_1": "hit, call \\#1 (TTL 5m)", "hit_by_pos_2": "hit, call \\#2",
              "hit_by_pos_3plus": "hit, calls \\#3+", "hit_ttl1": "hit @ TTL 1 min",
              "hit_ttl5": "hit @ TTL 5 min", "hit_ttl60": "hit @ TTL 60 min",
              "top5_sess": "req.\\ share top-5\\% sessions", "gap_intra_p50": "intra-turn gap P50 (s)",
              "gap_intra_p95": "intra-turn gap P95 (s)", "gap_cross_p50": "cross-turn gap P50 (s)",
              "gap_cross_p95": "cross-turn gap P95 (s)", "compact_sess_share": "sessions w/ compaction",
              "compact_tok_share": "input-token share of those"}
    src = {"hit_by_pos": "Copilot paper", "hit_ttl": "TraceLab", "top5": "Ant", "gap": "Copilot paper", "compact": "Copilot paper"}
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Held-out published targets (never used in fitting) vs.\ the real test split and generated "
             r"traces (split 0, seed 0). Sources: the Copilot paper~\citep{s3-copilot}, TraceLab~\citep{s3-tracelab}, "
             r"Ant~\citep{s3-ant}; exact section references in \texttt{experiments/s3/targets.yaml}. "
             r"Copilot and Ant are different agents and populations, so these are directional checks. "
             r"Copilot-Azure: the same statistics measured by our scripts on that release (10\% session sample). "
             r"Hit ratios are simulated (logical prefix chains, TTL on the idle gap) for every column; the "
             r"TraceLab published sweep uses the same idealized rule.}",
             r"\label{tab:s3-targets}", r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{llr" + "r" * len(cols) + "}", r"\toprule",
             "Statistic & Src & Pub. & " + " & ".join(c.replace("Real-test", "TraceLab test") for c in cols) + r" \\",
             r"\midrule"]
    for t in tg:
        k = t["key"]
        if k in TARGET_SKIP:
            continue
        nd = 0 if "gap" in k else 3
        s = next(v for p, v in src.items() if k.startswith(p))
        cells = [_fmt(val(summ[c], k), nd) if c in summ else r"\textcolor{red}{TBD}" for c in cols]
        lines.append(f"{pretty[k]} & {s} & {_fmt(float(t['value']), nd)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def archetype_table(m: ArchetypeModel, path: Path):
    cl = m.clustering
    sil = dict(zip(cl["selection"]["k"], cl["selection"]["silhouette"]))
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Archetypes clustered from per-user features (k-means, $k=" + str(cl["k"])
             + r"$ by silhouette $=" + f"{sil[cl['k']]:.2f}" + r"$; bootstrap ARI $="
             + _fmt(cl["bootstrap_ari"], 2) + r"$), with per-user medians next to the nearest Copilot type "
             r"(absolute / population-relative matching). Copilot values from its user-type table~\citep{s3-copilot}.}",
             r"\label{tab:s3-archetypes}", r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{lrrrrrll|rrrrr}", r"\toprule",
             r" & \multicolumn{5}{c}{Ours (per-user medians)} & \multicolumn{2}{c|}{Nearest type} "
             r"& \multicolumn{5}{c}{Copilot (abs.\ match)} \\",
             r"Cl. & \%users & sess. & turns & tools/turn & tok/turn & abs. & rel. & \% & sess. & turns & tools/turn & tok/turn \\",
             r"\midrule"]
    for n, a in m.archetypes.items():
        um = a["user_medians"]
        c = COPILOT_TYPES.get(a["copilot_abs"], {})
        lines.append(" & ".join([
            n, f"{100 * a['user_share']:.1f}", f"{um.get('sessions_per_user', np.nan):.0f}",
            f"{um.get('turns_per_user', np.nan):.0f}", f"{um.get('tools_per_turn', np.nan):.1f}",
            f"{um.get('tokens_per_turn', np.nan) / 1e3:.0f}K", str(a["copilot_abs"]), str(a["copilot_rel"]),
            f"{c.get('share', np.nan):.1f}", f"{c.get('sessions', np.nan):.0f}", f"{c.get('turns', np.nan):.0f}",
            f"{c.get('tools_per_turn', np.nan):.1f}", f"{c.get('tokens_per_turn', np.nan) / 1e3:.0f}K"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def numbers_tex(path: Path, vals: dict):
    lines = ["% Auto-generated by experiments/s3/make_all.py; do not edit."]
    for k, v in vals.items():
        lines.append(r"\renewcommand{\s3" + k + "}{" + str(v) + "}")
    path.write_text("\n".join(lines).replace(r"\s3", r"\sThree") + "\n", encoding="utf-8")


# -------------------------------------------------------------------- figures
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_ttl(summ, path):
    """Printed at 0.49 linewidth (~3.2 in): fonts are 8 pt at print size; legend outside the axes."""
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    xs = [1, 5, 10, 60, 240]
    for g in ["Real-test", "R-train", *[g for g in MAIN if g in summ]]:
        S = summ[g]
        y = [S[f"hit_ttl{m}"] for m in scoring.TTLS_MIN] + [S["hit_inf"]]
        ax.plot(xs, y, color=PAL[g], ls=LS[g], marker="o", ms=3, label=g.replace("Real-test", "Real"))
    ax.scatter([1, 5, 60], [0.854, 0.94, 0.986], marker="x", color="#52514e", s=25, zorder=5,
               label="TraceLab pub.")
    ax.set_xscale("log")
    ax.set_xticks(xs, ["1m", "5m", "10m", "60m", r"$\infty$"])
    ax.minorticks_off()
    ax.set_xlabel("KV TTL (session scope)")
    ax.set_ylabel("hit ratio (token-weighted)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.28), columnspacing=0.8,
              handlelength=1.6, borderaxespad=0)
    _save(fig, path)


def fig_gaps(summ, path):
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for g in ["Real-test", "G1", "G2", "G5"]:
        if g not in summ:
            continue
        x = np.sort(np.maximum(summ[g]["gap"], 1e-2))
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=PAL[g], ls=LS[g], label=g.replace("Real-test", "Real"))
    for v in (60, 300, 600):
        ax.axvline(v, color="#c3c2b7", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("gap before request (s)")
    ax.set_ylabel("CDF")
    ax.legend(fontsize=6)
    _save(fig, path)


def fig_active(summ, path):
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    for g in ["Real-test", "G1", "G4", "G5"]:
        if g not in summ:
            continue
        a = summ[g]["active"]
        k = 24 if len(a) > 24 * 14 else 3   # daily moving average for long traces
        a = np.convolve(a, np.ones(k) / k, mode="same")
        ax.plot(np.arange(len(a)) / 24, a, color=PAL[g], ls=LS[g], lw=1.2, label=g.replace("Real-test", "Real"))
    ax.set_xlabel("day")
    ax.set_ylabel("active sessions (daily avg.)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.28), columnspacing=0.8,
              handlelength=1.6, borderaxespad=0)
    _save(fig, path)


def fig_hitpos(summ, path):
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    x = np.arange(1, scoring.MAX_POS + 1)
    for g in ["Real-test", "G1", "G2", "G5"]:
        if g in summ:
            ax.plot(x, summ[g]["hit_by_pos"], color=PAL[g], ls=LS[g], marker="o", ms=3,
                    label=g.replace("Real-test", "Real"))
    ax.scatter([1, 2, 3], [0.45, 0.86, 0.93], marker="x", color="#52514e", s=25, zorder=5, label="Copilot paper")
    ax.set_xlabel("step position in turn (10 = 10+)")
    ax.set_ylabel("hit ratio (TTL 5 min)")
    ax.set_ylim(0.4, 1.02)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.28), columnspacing=0.8,
              handlelength=1.6, borderaxespad=0)
    _save(fig, path)


def fig_archetypes(m: ArchetypeModel, path):
    cl = m.clustering["selection"]
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.1))
    axs[0].plot(cl["k"], cl["silhouette"], marker="o", color=PAL["G1"])
    axs[0].axvline(m.clustering["k"], color="#c3c2b7", lw=0.8)
    axs[0].set(xlabel="k", ylabel="silhouette (k-means)")
    axs[1].plot(cl["k"], cl["bic_gmm_diag"], marker="o", color=PAL["G2"])
    axs[1].set(xlabel="k", ylabel="BIC (diag GMM)")
    ax = axs[2]
    for n, a in m.archetypes.items():
        um = a["user_medians"]
        ax.scatter(max(um["tools_per_turn"], 0.05), um["tokens_per_turn"], s=20 + 300 * a["user_share"],
                   color=PAL["G3"], edgecolor="#fcfcfb", lw=1, zorder=3)
        ax.annotate(n, (max(um["tools_per_turn"], 0.05), um["tokens_per_turn"]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    for t, c in COPILOT_TYPES.items():
        ax.scatter(max(c["tools_per_turn"], 0.05), c["tokens_per_turn"], s=20 + 3 * c["share"] * 1,
                   marker="s", color="#52514e", zorder=3)
        ax.annotate(t, (max(c["tools_per_turn"], 0.05), c["tokens_per_turn"]), fontsize=6,
                    xytext=(3, -8), textcoords="offset points", color="#52514e")
    ax.set(xscale="log", yscale="log", xlabel="tools / turn (median)", ylabel="tokens / turn (median)")
    _save(fig, path)


# ----------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="tracelab")
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--outdir", default=None, help="dir with tables/ and figs/ (default: report/ or synthetic out)")
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--unit", default="user", choices=["user", "session"])
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--levels", default=",".join(ladder.DEFAULT_LEVELS))
    ap.add_argument("--from-results", action="store_true",
                    help="reuse out/<source>/ladder_results.csv; recompute only split 0 / seed 0 summaries "
                         "of G0-G5 for figures and the targets table (deterministic: identical to the full run)")
    a = ap.parse_args(argv)

    if a.synthetic:
        from .synth_data import make
        df, src = make(), "synthetic"
    else:
        p = Path(a.parquet) if a.parquet else ROOT / "data" / "processed" / f"{a.source}.parquet"
        df, src = pd.read_parquet(p), a.source
    df = df[df["t_abs"].notna()].copy()
    out = Path(a.outdir) if a.outdir else (HERE / "out" / "synthetic" if a.synthetic else ROOT / "report")
    run = HERE / "out" / src
    for d in (out / "tables", out / "figs", run):
        d.mkdir(parents=True, exist_ok=True)

    # 1. archetype study on ALL users (shares are a population statement)
    m_all = ArchetypeModel.fit(df, unit=a.unit, k=a.k, seed=0)
    m_all.to_yaml(run / "archetypes_all.yaml")
    archetype_table(m_all, out / "tables" / "s3_archetypes.tex")
    fig_archetypes(m_all, out / "figs" / "s3_archetypes.pdf")

    # 2. ladder over user splits x generator seeds
    levels = a.levels.split(",")
    res, summ0 = [], None
    if a.from_results:
        res = [pd.read_csv(run / "ladder_results.csv")]
        _, summ0, model0, traces0 = ladder.run_split(df, 0, (0,), [g for g in levels if g in MAIN], a.unit, a.k,
                                                     keep_traces=True)
    for sp in ([] if a.from_results else range(a.splits)):
        r, summ, model, traces = ladder.run_split(df, sp, tuple(range(a.seeds)), levels, a.unit, a.k,
                                                  keep_traces=(sp == 0))
        res.append(r)
        if sp == 0:
            summ0, model0, traces0 = summ, model, traces
            model.to_yaml(run / "archetypes.yaml")
    import pickle
    with open(run / "summ0.pkl", "wb") as f:  # split-0 / seed-0 summaries (figures, targets table)
        pickle.dump(summ0, f)
    res = pd.concat(res, ignore_index=True)
    res.to_csv(run / "ladder_results.csv", index=False)
    res.groupby("gen").agg(["mean", "std"]).to_csv(run / "ladder_summary.csv")
    n_runs = f"{a.splits} user splits $\\times$ {a.seeds} seeds"
    ladder_table(res, out / "tables" / "s3_ladder.tex", n_runs)
    extra = {}
    cop = ROOT / "data" / "processed" / "copilot_azure_sample.parquet"
    if cop.exists() and not a.synthetic:
        from .copilot_archetypes import load, run as cop_run, table as cop_table
        cdf = load(cop)
        lo, hi = 1780272000.0, 1780876800.0  # 2026-06-01 .. 2026-06-08 UTC (drop clock-skewed rows)
        cdf = cdf[(cdf["t_abs"] >= lo) & (cdf["t_abs"] < hi)]
        extra["Copilot-Azure"] = scoring.summarize(cdf, lo, hi - lo)
        cr = cop_run(cop)
        cop_table(cr, out / "tables" / "s3_copilot.tex")
        (run / "copilot_archetypes.json").write_text(json.dumps(
            {"n_sessions": cr["n_sessions"], "rule_share": cr["rule_share"], "k_sil": cr["sil"]["k"],
             "k5_type_share": cr["k5"]["type_share"], "k5_ari": cr["k5"]["ari"],
             "k5_clusters": cr["k5"]["clusters"].round(3).to_dict(orient="index")}, indent=1, default=str))
    targets_table(summ0, out / "tables" / "s3_targets.tex", extra)
    fig_active(summ0, out / "figs" / "s3_active.pdf")
    fig_hitpos(summ0, out / "figs" / "s3_hitpos.pdf")

    # 3. a Mooncake JSONL sample of G5 (AIPerf mooncake_trace format)
    if "G5" in traces0:
        g5 = traces0["G5"]
        keep = g5["session_id"].drop_duplicates().head(200)
        write_mooncake(g5[g5["session_id"].isin(keep)], run / "g5_sample.mooncake.jsonl")

    # 4. inline numbers for the text
    cl = m_all.clustering
    sil = dict(zip(cl["selection"]["k"], cl["selection"]["silhouette"]))
    chk = scoring.cross_check_core(traces0["Real-test"]) if "Real-test" in traces0 else None
    vals = {"Nusers": df["client_id"].nunique(), "Nsess": df["session_id"].nunique(),
            "Nreq": len(df), "K": cl["k"], "Sil": f"{sil[cl['k']]:.2f}",
            "ARI": f"{cl['bootstrap_ari']:.2f}" if cl["bootstrap_ari"] is not None else "n/a",
            "Runs": n_runs, "Alpha": f"{AgentAlpha(df):.2f}",
            "CoreCheck": "n/a" if chk is None else ", ".join(
                f"{int(t // 60)}\,min {100 * a:.1f}/{100 * b:.1f}\%" for t, (a, b) in chk.items())}
    numbers_tex(out / "tables" / "s3_numbers.tex", vals)
    (run / "numbers.json").write_text(json.dumps({k: str(v) for k, v in vals.items()}, indent=1))
    print(res.groupby("gen")[[c for c, _ in COLS]].mean().round(3).to_string())
    print("wrote", out / "tables", out / "figs", run)


def AgentAlpha(df):
    from agentgen.gen.timeline import fit_pareto_alpha_gini
    return fit_pareto_alpha_gini(df.groupby("client_id")["session_id"].nunique().to_numpy())["alpha"]


if __name__ == "__main__":
    main()
