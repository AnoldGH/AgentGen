"""W3: call-sequence generator. Small synthetic data only (no trace files)."""
import numpy as np
import pandas as pd
import pytest

import agentgen  # noqa: F401
from agentgen.sessions import phi
from agentgen.sessions import calls as C
from agentgen.sessions.calls import TOLERANCE, CallModel, fit_calls
from agentgen.sessions.types import Call, Session, to_unified

CATS = ["Bash", "Read", "Edit", "Task", "mystery"]


def make_frame(n_sessions=160, seed=0):
    """Toy agentic sessions: turns of tool loops, growing prompts, compaction near 160K (anthropic)
    or 230K (openai), tool-dependent waits, long human pauses."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        prov = s % 3 == 0
        win = 230_000 if prov else 160_000
        turns = int(rng.geometric(0.35))
        med = float(np.exp(rng.normal(7.0, 0.6)))
        big = s % 8 == 0
        prompt, t, k, lat_prev = int(rng.integers(8000, 30000)), 0.0, 0, 0.0
        tw = float(np.exp(rng.normal(0.0, 1.0)))
        for turn in range(turns):
            steps = int(rng.geometric(0.02 if big else 0.2))
            for j in range(steps):
                gap = 0.0
                if k:
                    gap = float(np.exp(rng.normal(5, 1.5))) if j == 0 else tw * float(np.exp(rng.normal(0, 1)))
                    if prompt > win:
                        prompt = int(prompt * rng.uniform(0.1, 0.3))
                    else:
                        prompt += int(med * np.exp(rng.normal(0, 1.0))) * (8 if big else 1)
                    t += lat_prev + gap
                lat_prev = float(rng.gamma(2.0, 2.0))
                rows.append(dict(source="toy", client_id=f"u{s % 7}", session_id=f"s{s:03d}", parent_session_id=None,
                                 req_idx=k, turn_idx=turn, kind="user" if j == 0 else "tool_result", t_abs=None,
                                 t_rel=t, in_tokens=prompt, new_tokens=None, cached_tokens_reported=None,
                                 out_tokens=int(rng.integers(20, 900)), hash_ids=None, block_size=None,
                                 gap_before_s=None if k == 0 else gap,
                                 tool_names=[str(rng.choice(CATS, p=[.5, .25, .15, .05, .05]))] if j < steps - 1 else None,
                                 tool_latency_s=None, is_error=None, latency_s=lat_prev,
                                 model="gpt-5" if prov else "claude-x"))
                k += 1
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def train():
    return make_frame()


@pytest.fixture(scope="module")
def model(train):
    return fit_calls(train)


def _regen(model, feats, seed=0, compaction="auto"):
    rng = np.random.default_rng(seed)
    ss = [Session(id=f"g{i:04d}", parent_id=None, start_offset_s=0.0, features=x,
                  calls=model.generate(x, rng, compaction=compaction))
          for i, x in enumerate(feats[phi.FEATURES].to_dict("records"))]
    return ss, phi.session_features(to_unified(ss))


def test_api_and_types(model, train):
    assert isinstance(model, CallModel)
    x = model.train_features.iloc[3][phi.FEATURES].to_dict()
    calls = model.generate(x, np.random.default_rng(0))
    assert all(isinstance(c, Call) for c in calls) and len(calls) == int(x["calls"])
    assert all(c.hash_ids is None and c.spawns == [] for c in calls)
    assert calls[0].kind == "user" and calls[0].gap_before_s == 0 and calls[0].new_tokens == calls[0].in_tokens
    assert {c.kind for c in calls} <= {"user", "tool_result"}
    assert all(c.in_tokens >= 0 and c.out_tokens >= 0 and 0 <= c.new_tokens <= max(c.in_tokens, 0) or c.idx == 0
               or c.new_tokens >= 0 for c in calls)
    assert all(c.gap_before_s >= 0 and c.latency_s >= 0 for c in calls)
    # deterministic given the generator state
    again = model.generate(x, np.random.default_rng(0))
    assert [(c.in_tokens, c.gap_before_s) for c in calls] == [(c.in_tokens, c.gap_before_s) for c in again]


@pytest.mark.parametrize("design", ["pooled", "knn"])
def test_realizes_features(train, design):
    """Features recomputed from the generated session equal the requested ones (TOLERANCE)."""
    m = fit_calls(train, design=design, loo=True)
    f = m.train_features
    ss, g = _regen(m, f)
    assert (g["calls"].to_numpy() == f["calls"].to_numpy()).all()
    assert (g["turns"].to_numpy() == f["turns"].to_numpy()).all()
    assert (g["first_prompt"].to_numpy() == f["first_prompt"].to_numpy()).all()
    for c in phi.FEATURES:                      # NaN where and only where the request has NaN
        if c not in ("cacheable_share",):
            assert (g[c].isna().to_numpy() == f[c].isna().to_numpy()).all(), c
    ok = (g["compactions"].to_numpy() == f["compactions"].to_numpy())
    assert ok.mean() >= 0.97
    for c, tol in (("out_tokens_med", TOLERANCE["out_tokens_med"]), ("tool_wait_med_s", 0.011),
                   ("human_pause_med_s", 0.011)):
        e = np.abs(g[c] - f[c]).dropna()
        assert e.max() <= tol, (c, e.max())
    e = np.abs(g["new_tokens_med"] - f["new_tokens_med"]).dropna()
    assert (e <= TOLERANCE["new_tokens_med"]).mean() >= 0.95 and np.median(e) == 0
    for c in phi.TOOL_SHARE:
        assert np.abs(g[c] - f[c]).dropna().max() < 1e-9, c
    rel = (np.abs(g["duration_s"] - f["duration_s"]) / f["duration_s"].clip(lower=1.0))
    assert (rel <= TOLERANCE["duration_rel"]).mean() >= 0.97


def test_compaction_flags_match_phi(model):
    f = model.train_features
    ss, g = _regen(model, f, seed=1)
    for s, n in zip(ss, g["compactions"]):
        assert sum(c.compaction for c in s.calls) == n
    comp = [c for s in ss for c in s.calls if c.compaction]
    assert comp, "toy data compacts"
    prev = {id(c): s.calls[c.idx - 1] for s in ss for c in s.calls if c.compaction}
    assert all(c.in_tokens < 0.5 * prev[id(c)].in_tokens and prev[id(c)].in_tokens >= 20000 for c in comp)


def test_free_hazard_is_calibrated(model):
    """With the requested count ignored, the hazard reproduces roughly the training share of compacting sessions."""
    f = model.train_features
    shares = [float((_regen(model, f, seed=s, compaction="hazard")[1]["compactions"] > 0).mean()) for s in range(3)]
    real = float((f["compactions"] > 0).mean())
    assert real > 0.03
    assert abs(np.mean(shares) - real) < 0.06, (shares, real)


def test_hazard_rises_with_utilization(model):
    logS = model.par["haz_logS"][0]          # anthropic/standard: toy compacts above 160K = u 0.8
    h = -np.diff(np.r_[0.0, logS])
    lo, hi = h[: int(0.7 / C.HAZ_DU)].max(), h[int(0.8 / C.HAZ_DU): int(1.0 / C.HAZ_DU)].max()
    assert lo < 0.05 < hi


def test_nan_and_odd_requests(model):
    rng = np.random.default_rng(0)
    one = model.generate({"calls": 1, "turns": 1, "first_prompt": 1234, "duration_s": 7.5, "out_tokens_med": 50}, rng)
    assert len(one) == 1 and one[0].in_tokens == 1234 and abs(one[0].latency_s - 7.5) < 1e-9 and one[0].out_tokens == 50
    # nothing but the counts: every missing median is drawn from the training population
    bare = model.generate({"calls": 12, "turns": 3}, rng)
    assert len(bare) == 12 and sum(c.kind == "user" for c in bare) == 3
    # no turn information (Weka-like row): kinds are unknown, so phi reports turns as NaN again
    nt = model.generate({"calls": 6, "turns": np.nan, "first_prompt": 5000, "new_tokens_med": 300}, rng)
    assert {c.kind for c in nt} == {"unknown"}
    # more turns than calls cannot be realized: turns are clipped to calls
    assert sum(c.kind == "user" for c in model.generate({"calls": 3, "turns": 9}, rng)) == 3
    # accepts a pandas row
    row = model.train_features.iloc[0]
    assert len(model.generate(row, rng)) == int(row["calls"])


def test_helpers():
    rng = np.random.default_rng(0)
    v = rng.lognormal(5, 1, 11)
    s = C._order_stat_scale(v, 100.0, 1.0)
    assert abs(np.median(s) - 100.0) < 1e-9
    r = C._round_keep_median(C._order_stat_scale(rng.lognormal(5, 1, 10), 100.5, 1.0), 100.5)
    assert np.median(r) == 100.5 and (r == np.rint(r)).all()
    t = C._temper(s, C._pivot(s), 1.0, 0.3)
    assert abs(np.median(t) - 100.0) < 1e-9 and t.sum() < s.sum()
    assert C._largest_remainder(np.array([0.5, 0.25, 0.25, 0, 0]), 7).sum() == 7
    o = C._sticky_order(np.array([5, 3, 0, 2, 0]), 0.3, rng)
    assert np.bincount(o, minlength=5).tolist() == [5, 3, 0, 2, 0]
    p = C._replay(1000, np.array([0, 10, 20, 30.0]), np.array([2]), np.array([0.5]))
    assert p.tolist() == [1000, 1010, 505, 535]
    u = C._ar_uniform(20000, 0.5, rng)
    assert 0.4 < np.corrcoef(u[1:], u[:-1])[0, 1] < 0.55 and abs(u.mean() - 0.5) < 0.02


def test_yaml_record(model, tmp_path):
    import yaml
    p = tmp_path / "calls.yaml"
    model.to_yaml(p)
    rec = yaml.safe_load(p.read_text(encoding="utf-8"))
    for k in ("turn_lengths", "tools", "new_tokens", "out_tokens", "tool_wait", "human_pause", "latency",
              "rewrites", "compaction", "feature_fallbacks"):
        assert k in rec, k
    st = rec["new_tokens"]["strata"]
    assert all(v["family"] in ("lognormal", "empirical", "const") and "n" in v for v in st.values())
    assert rec["compaction"]["n_events"] > 0 and "hazard" in rec["compaction"]["strata"]["anthropic/standard"]


def make_rewrite_frame(n_sessions=150, seed=3):
    """Copilot-like sessions: a quarter of the calls trim the prompt by ~1% and reuse all of it
    (zero new tokens), so rewrites sit BELOW the session median. No provider, no compaction."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        n = int(rng.integers(8, 60))
        med = float(np.exp(rng.normal(6.8, 0.4)))
        prompt, t = int(rng.integers(8000, 20000)), 0.0
        for k in range(n):
            new = prompt
            if k:
                if rng.random() < 0.25:
                    prompt, new = int(prompt * rng.uniform(0.98, 0.999)), 0
                else:
                    new = int(med * np.exp(rng.normal(0, 0.8)))
                    prompt += new
                t += 3.0
            rows.append(dict(source="toy", client_id=None, session_id=f"r{s:03d}", parent_session_id=None, req_idx=k,
                             turn_idx=k // 6, kind="user" if k % 6 == 0 else "tool_result", t_abs=None, t_rel=t,
                             in_tokens=prompt, new_tokens=new, cached_tokens_reported=None, out_tokens=100,
                             hash_ids=None, block_size=None, gap_before_s=None if k == 0 else 2.0,
                             tool_names=["Read"] if k % 6 != 5 and k != n - 1 else None, tool_latency_s=None,
                             is_error=None, latency_s=1.0, model="Model A"))
    return pd.DataFrame(rows)


def test_rewrites_below_the_median():
    """Rewrites that keep the whole prompt are part of the new-token distribution: their zeros are
    generated, the appends are not squeezed, and the session median is still realized."""
    train = make_rewrite_frame()
    m = fit_calls(train)
    f = m.train_features
    assert f["provider"].isna().all()                      # the pooled (unknown provider) tables are used
    ss, g = _regen(m, f)
    e = np.abs(g["new_tokens_med"] - f["new_tokens_med"]).dropna()
    assert (e <= TOLERANCE["new_tokens_med"]).mean() >= 0.97
    d = phi.prep(train)
    real = d["new_tokens"].to_numpy(float)[~d["first"].to_numpy()]
    gd = phi.prep(to_unified(ss))
    gen = gd["new_tokens"].to_numpy(float)[~gd["first"].to_numpy()]
    assert abs((real == 0).mean() - (gen == 0).mean()) < 0.04 and (real == 0).mean() > 0.2
    assert phi.w1(real, gen) < 0.08
    shrink = lambda x: float((np.diff(x["in_tokens"].to_numpy(float))[~x["first"].to_numpy()[1:]] < 0).mean())
    assert abs(shrink(d) - shrink(gd)) < 0.03
