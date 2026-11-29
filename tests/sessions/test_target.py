"""W6 target reweighting: constraint kinds, solver optimality, refusals, buckets, calibration, wiring."""
import numpy as np
import pandas as pd
import pytest

from agentgen.sessions import sampler as S
from agentgen.sessions import target as T

from test_sampler import make_feats  # tests/sessions is on sys.path (pytest rootdir mode)


@pytest.fixture(scope="module")
def feats():
    f = make_feats(1500, seed=3)
    f["workload_type"] = np.where(f["calls"] > 20, "long", np.where(f["turns"] > 1, "chat", "oneshot"))
    return f


def wq(f, col, q, w):
    return T.weighted_quantile(f[col].to_numpy(float), q, w)


# ----------------------------------------------------------------------------- constraints
def test_moment_target_log_and_linear(feats):
    w, d = T.solve_weights(feats, T.Mean("duration_s", factor=2.0))
    g0 = np.exp(np.log(feats["duration_s"]).mean())
    assert np.isclose(np.exp((w * np.log(feats["duration_s"])).sum()), 2 * g0, rtol=1e-6)
    assert np.isclose(w.sum(), 1) and (w > 0).all() and d["status"] == "ok" and d["constraints"][0]["met"]
    w, d = T.solve_weights(feats, T.Mean("out_tokens_med", value=300.0, scale="linear"))
    assert np.isclose((w * feats["out_tokens_med"]).sum(), 300.0, rtol=1e-6)


def test_log_mean_tilt_is_a_power_law(feats):
    """Minimum KL under a log-mean constraint: log w is linear in log x."""
    w, _ = T.solve_weights(feats, T.Mean("duration_s", factor=0.5))
    lx, lw = np.log(feats["duration_s"].to_numpy()), np.log(w)
    assert abs(np.corrcoef(lx, lw)[0, 1]) > 1 - 1e-9


def test_quantile_and_shift(feats):
    w, d = T.solve_weights(feats, T.Quantile("duration_s", 0.5, value=400.0))
    assert np.isclose(w[feats["duration_s"] <= 400.0].sum(), 0.5, atol=1e-8)
    assert abs(wq(feats, "duration_s", 0.5, w) / 400.0 - 1) < 0.02
    w, d = T.solve_weights(feats, T.Shift("duration_s", 2.0))
    assert len(d["constraints"]) == 9 and all(r["met"] for r in d["constraints"])
    for q in (0.1, 0.5, 0.9):
        assert abs(wq(feats, "duration_s", q, w) / (2 * wq(feats, "duration_s", q, None)) - 1) < 0.03


def test_quantile_on_feature_with_nan_is_among_defined(feats):
    x = feats["tool_wait_med_s"].to_numpy()
    v = 2 * np.nanmedian(x)
    w, d = T.solve_weights(feats, T.Quantile("tool_wait_med_s", 0.5, factor=2.0))
    ok = ~np.isnan(x)
    assert np.isclose(w[ok & (x <= v)].sum() / w[ok].sum(), 0.5, atol=1e-8)
    assert abs(d["constraints"][0]["target"] / v - 1) < 0.02


def test_share_and_mixture(feats):
    base = float((feats["compactions"] > 0).mean())
    w, d = T.solve_weights(feats, T.Share("compactions > 0", factor=2.0))
    assert np.isclose(w[feats["compactions"] > 0].sum(), 2 * base, atol=1e-8)
    w, d = T.solve_weights(feats, T.Mixture("provider", {0: 0.2, 1: 0.8}))
    assert np.isclose(w[feats["provider"] == 1].sum(), 0.8, atol=1e-8)
    # raking property: inside a cell the relative weights are untouched
    for v in (0, 1):
        cell = w[feats["provider"] == v]
        assert np.allclose(cell, cell[0])
    w, d = T.solve_weights(feats, T.Mixture("duration_s", [0.2, 0.5, 0.3], edges=[0, 60, 3600, np.inf]))
    dur = feats["duration_s"]
    assert np.allclose([w[dur < 60].sum(), w[(dur >= 60) & (dur < 3600)].sum(), w[dur >= 3600].sum()], [0.2, 0.5, 0.3], atol=1e-8)
    w, d = T.solve_weights(feats, T.Mixture("workload_type", {"long": 0.6, "chat": 0.3, "oneshot": 0.1}))
    assert np.isclose(w[feats["workload_type"] == "long"].sum(), 0.6, atol=1e-8)


def test_mixture_summing_to_one_excludes_unlisted(feats):
    w, d = T.solve_weights(feats, T.Mixture("workload_type", {"long": 0.5, "chat": 0.5}), min_ess=0)
    assert w[feats["workload_type"] == "oneshot"].sum() == 0
    assert np.isclose(w[feats["workload_type"] == "long"].sum(), 0.5, atol=1e-8)


def test_several_constraints_at_once(feats):
    t = T.Target([T.Quantile("duration_s", 0.5, factor=2.0), T.Share("compacted", factor=1.5),
                  T.Mixture("provider", {0: 0.5, 1: 0.5}), T.Mean("calls", factor=1.3)])
    w, d = T.solve_weights(feats, t)
    assert d["status"] == "ok" and all(r["met"] for r in d["constraints"])
    assert d["ess"] == pytest.approx(1 / (w ** 2).sum()) and d["max_weight"] == pytest.approx(w.max())
    assert np.isclose(w[feats["provider"] == 0].sum(), 0.5, atol=1e-8)
    assert np.allclose(T.tilt_weights(feats, d), w, atol=1e-12)


def test_minimum_kl_among_feasible_weights(feats):
    """Any other weights meeting the same constraint are farther from uniform in KL."""
    cons = T.Quantile("duration_s", 0.5, factor=2.0)
    w, d = T.solve_weights(feats, cons)
    n = len(feats)
    kl = lambda p: float((p[p > 0] * np.log(p[p > 0] * n)).sum())
    assert d["kl"] == pytest.approx(kl(w))
    below = (feats["duration_s"] <= d["constraints"][0]["target"]).to_numpy()
    r = np.random.default_rng(0)
    for _ in range(5):
        p = r.random(n) + 0.5
        p[below] *= 0.5 / p[below].sum()
        p[~below] *= 0.5 / p[~below].sum()
        assert kl(p) > kl(w)


def test_from_spec_matches_objects(feats):
    spec = [{"kind": "quantile", "feature": "duration_s", "q": 0.5, "value": 500},
            {"kind": "share", "where": "compactions > 0", "factor": 1.5},
            {"kind": "mixture", "feature": "provider", "shares": {"0": 0.4, "1": 0.6}}]
    w1, _ = T.solve_weights(feats, spec)
    w2, _ = T.solve_weights(feats, [T.Quantile("duration_s", 0.5, value=500), T.Share("compactions > 0", factor=1.5),
                                    T.Mixture("provider", {0: 0.4, 1: 0.6})])
    assert np.allclose(w1, w2)
    with pytest.raises(T.TargetError):
        T.Target.from_spec([{"kind": "nonsense"}])


def test_identity_target_returns_base(feats):
    w, d = T.solve_weights(feats, T.Mean("calls", factor=1.0))
    assert np.allclose(w, 1 / len(feats)) and d["ess"] == pytest.approx(len(feats))


# -------------------------------------------------------------------------------- refusals
def test_refuses_target_outside_support(feats):
    for bad in (T.Quantile("duration_s", 0.5, value=1e12), T.Mean("duration_s", value=1e12),
                T.Share("children > 0", 0.3), T.Share("calls > 1e9", 0.1), T.Mean("children", value=3.0),
                T.Share("no_such_column > 1", 0.5), T.Share("compacted", factor=20.0)):
        with pytest.raises(T.TargetError) as e:
            T.solve_weights(feats, bad)
        assert e.value.diagnostics["status"] == "outside_support", bad
    w, d = T.solve_weights(feats, T.Quantile("duration_s", 0.5, value=1e12), on_refuse="return")
    assert w is None and d["status"] == "outside_support" and d["reason"]


def test_refuses_jointly_infeasible(feats):
    with pytest.raises(T.TargetError) as e:
        T.solve_weights(feats, [T.Share("calls > 20", 0.9), T.Share("calls <= 20", 0.5)])
    assert e.value.diagnostics["status"] == "infeasible"
    assert not all(r["met"] for r in e.value.diagnostics["constraints"])


def test_refuses_ess_collapse_and_reports_reachable(feats):
    top = float(feats["calls"].quantile(0.995))
    cons = T.Share(f"calls > {top}", 0.9)
    with pytest.raises(T.TargetError) as e:
        T.solve_weights(feats, cons)
    d = e.value.diagnostics
    assert d["status"] == "ess_collapse" and d["ess"] < d["min_ess"]
    assert 0 < d["reachable"]["fraction"] < 1 and d["reachable"]["ess"] >= d["min_ess"] * 0.999
    w, d2 = T.solve_weights(feats, cons, min_ess=0)                 # explicit override returns the weights
    assert d2["status"] == "ok" and np.isclose(w[feats["calls"] > top].sum(), 0.9, atol=1e-8)
    assert d2["max_weight_ratio"] > 50


def test_warns_when_quantile_not_unique(feats):
    f = feats[(feats["calls"] <= 3) | (feats["calls"] >= 30)].reset_index(drop=True)
    w, d = T.solve_weights(f, T.Quantile("calls", 0.5, value=10.0), min_ess=0)
    assert d["status"] == "ok" and d["warnings"]


def test_bad_inputs(feats):
    with pytest.raises(T.TargetError):
        T.solve_weights(feats, T.Mean("calls"))                      # neither value nor factor
    with pytest.raises(T.TargetError):
        T.solve_weights(feats, T.Mean("calls", factor=2), base=np.zeros(len(feats)))
    with pytest.raises(T.TargetError):
        T.solve_weights(feats, T.Mixture("provider", {0: 0.7, 1: 0.7}))


# --------------------------------------------------------------------------------- buckets
def test_bucket_parsing_forms_agree(feats):
    a = T.Bucket.parse("600 <= duration_s < 3600 & provider == 1").mask(feats)
    b = T.Bucket.of({"duration_s": (600, 3600), "provider": 1}).mask(feats)
    c = ((feats["duration_s"] >= 600) & (feats["duration_s"] < 3600) & (feats["provider"] == 1)).to_numpy()
    assert (a == c).all() and (b == c).all() and c.any()
    assert (T.Bucket.parse("50 < calls").mask(feats) == (feats["calls"] > 50).to_numpy()).all()
    assert (T.Bucket.parse("compacted").mask(feats) == (feats["compactions"] > 0).to_numpy()).all()
    assert (T.Bucket.parse("!compacted and calls > 5").mask(feats) == ((feats["compactions"] == 0) & (feats["calls"] > 5)).to_numpy()).all()
    assert (T.Bucket.parse("workload_type == long").mask(feats) == (feats["workload_type"] == "long").to_numpy()).all()
    assert (T.Bucket.of({"workload_type": {"long", "chat"}}).mask(feats) == feats["workload_type"].isin(["long", "chat"]).to_numpy()).all()
    # NaN never satisfies a comparison, in either direction
    nan = feats["tool_wait_med_s"].isna().to_numpy()
    assert not T.Bucket.parse("tool_wait_med_s < 1e9").mask(feats)[nan].any()
    assert not T.Bucket.parse("has_fanout").mask(feats).any() and not T.Bucket.parse("!has_fanout").mask(feats).any()


def test_bucket_weights_is_restriction_of_base(feats):
    w, d = T.bucket_weights(feats, "calls > 20")
    m = (feats["calls"] > 20).to_numpy()
    assert (w[~m] == 0).all() and np.allclose(w[m], 1 / m.sum()) and d["ess"] == pytest.approx(m.sum())
    base = np.arange(1, len(feats) + 1.0)
    w, _ = T.bucket_weights(feats, "calls > 20", base=base)
    assert np.allclose(w[m] / w[m].sum(), base[m] / base[m].sum())
    with pytest.raises(T.TargetError) as e:
        T.bucket_weights(feats, "calls > 1e9")
    assert e.value.diagnostics["status"] == "outside_support"
    with pytest.raises(T.TargetError) as e:
        T.bucket_weights(feats, f"calls > {feats['calls'].nlargest(5).iloc[-1]}")
    assert e.value.diagnostics["status"] == "ess_collapse"


def test_target_inside_a_bucket(feats):
    w, d = T.resolve_weights(feats, target=T.Quantile("duration_s", 0.5, factor=1.5), cond="provider == 1")
    m = (feats["provider"] == 1).to_numpy()
    assert (w[~m] == 0).all() and d["cond"]["n_support"] == m.sum()
    v = d["constraints"][0]["target"]
    assert v == pytest.approx(1.5 * np.median(feats["duration_s"][m]), rel=0.02)      # factor is relative to the bucket
    assert np.isclose(w[m & (feats["duration_s"] <= v).to_numpy()].sum(), 0.5, atol=1e-8)


# --------------------------------------------------------------------------- with a sampler
def test_weights_drive_the_sampler(feats):
    s = S.fit_sampler(feats)
    w, d = T.solve_weights(feats, T.Mixture("provider", {0: 0.1, 1: 0.9}))
    x = s.sample(4000, np.random.default_rng(0), weights=w)
    assert abs((x["provider"] == 1).mean() - 0.9) < 0.02                 # provider is copied from the donor
    assert T.measure(x, d)["share(provider == 1)"] == pytest.approx((x["provider"] == 1).mean())
    wb, _ = T.bucket_weights(feats, "!compacted")
    x = s.sample(500, np.random.default_rng(0), weights=wb)
    assert (x["compactions"] == 0).all()                                  # structural zeros are inherited


def test_sample_in_bucket_rejects_leaks(feats):
    s = S.fit_sampler(feats)
    b = "300 <= duration_s < 1000"
    w, _ = T.bucket_weights(feats, b)
    plain = s.sample(2000, np.random.default_rng(1), weights=w)
    assert T.in_bucket(plain, b).mean() < 0.99                            # the bootstrap leaks at the edges
    x, acc = T.sample_in_bucket(s, 700, np.random.default_rng(1), b, feats, weights=w)
    assert len(x) == 700 and T.in_bucket(x, b).all() and 0 < acc < 1
    xl, _ = T.sample_in_bucket(s, 50, np.random.default_rng(1), "workload_type == long", feats,
                               weights=T.bucket_weights(feats, "workload_type == long")[0])
    assert (feats["workload_type"].to_numpy()[xl["donor"]] == "long").all()


def test_pilot_calibration_removes_blur(feats):
    """A quantile target is blurred by the bootstrap; solving on pilot rows removes the bias."""
    s = S.fit_sampler(feats)
    cons = T.Quantile("duration_s", 0.5, factor=0.25)
    pilot = s.sample(8 * len(feats), np.random.default_rng(99)).drop(columns="provenance")
    w0, d0 = T.solve_weights(feats, cons)
    w1, d1 = T.solve_weights(feats, cons, pilot=pilot)
    assert d1["calibrated"] and not d0["calibrated"] and d1["constraints"][0]["met"]
    v = d0["constraints"][0]["target"]
    share = lambda w: float((s.sample(30000, np.random.default_rng(5), weights=w)["duration_s"] <= v).mean())
    e0, e1 = abs(share(w0) - 0.5), abs(share(w1) - 0.5)
    assert e1 < 0.015 and e1 < e0
    # same tilt family as the plain solution: two weight levels, split at the target value
    below = (feats["duration_s"] <= v).to_numpy()
    assert np.allclose(w1[below], w1[below][0]) and np.allclose(w1[~below], w1[~below][0])
    assert np.allclose(T.tilt_weights(feats, d1), w1, atol=1e-12)
    # on the pilot population the constraint holds; on the training rows it no longer does
    c = d1["constraints"][0]
    assert abs(c["achieved"] / v - 1) < 0.02 and c["achieved_rows"] < c["achieved"]
    with pytest.raises(T.TargetError):
        T.solve_weights(feats, cons, pilot=pilot.drop(columns="donor"))


def test_pilot_calibration_with_several_constraints_and_exact_pilot(feats):
    """A pilot that equals the training rows gives the plain solution back."""
    t = [T.Quantile("duration_s", 0.5, factor=2.0), T.Share("compacted", factor=1.5), T.Mixture("provider", {0: 0.5, 1: 0.5})]
    same = feats.assign(donor=np.arange(len(feats)))
    w0, _ = T.solve_weights(feats, t)
    w1, d1 = T.solve_weights(feats, t, pilot=same)
    assert np.allclose(w0, w1, atol=1e-9) and all(r["met"] for r in d1["constraints"])
    s = S.fit_sampler(feats)
    pilot = s.sample(8 * len(feats), np.random.default_rng(3)).drop(columns="provenance")
    w2, d2 = T.solve_weights(feats, t, pilot=pilot)
    assert d2["status"] == "ok" and all(r["met"] for r in d2["constraints"])
    m = T.measure(pilot, d2, weights=w2[pilot["donor"]] / np.bincount(pilot["donor"], minlength=len(feats))[pilot["donor"]])
    for r in d2["constraints"]:
        assert m[r["constraint"]] == pytest.approx(r["achieved"], rel=1e-9)


def test_generate_sessions_wiring(feats):
    """cond / target reach the sampler through generate_sessions; refusals propagate."""
    from agentgen.sessions import generate as G

    class Calls:
        def generate(self, xs, rng, compaction="auto"):
            return []
    m = G.Model(sampler=S.fit_sampler(feats), calls=Calls(), features=feats.reset_index(drop=True))
    out = G.generate_sessions(m, 300, cond="provider == 1", seed=1)
    assert all(s.features["provider"] == 1 for s in out) and out[0].provenance["cond"] == "provider == 1"
    out = G.generate_sessions(m, 300, cond="300 <= duration_s < 1000", cond_mode="reject", seed=1)
    assert all(300 <= s.features["duration_s"] < 1000 for s in out)
    out = G.generate_sessions(m, 2000, target=T.Mixture("provider", {0: 0.1, 1: 0.9}), seed=2)
    assert abs(np.mean([s.features["provider"] for s in out]) - 0.9) < 0.03 and "target" in out[0].provenance
    assert len(G.generate_sessions(m, 5, seed=0)) == 5                     # unsteered path unchanged
    with pytest.raises(T.TargetError):
        G.generate_sessions(m, 10, cond="calls > 1e9")
    m.features = None
    with pytest.raises(ValueError):
        G.generate_sessions(m, 10, cond="provider == 1")


def test_weighted_helpers():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert T.weighted_quantile(x, 0.5) == pytest.approx(2.5)
    assert T.weighted_quantile(x, 0.5, [0, 0, 1, 1]) == pytest.approx(3.5)
    assert T.weighted_w1(x, x + 2) == pytest.approx(2.0)
    assert T.weighted_w1(x, x, [1, 1, 0, 0], [0, 0, 1, 1]) == pytest.approx(2.0)
    assert T.ess([1, 1, 1, 1]) == pytest.approx(4) and T.ess([1, 0, 0, 0]) == pytest.approx(1)
    assert T.expected_duplicate_share(np.ones(1000), 1) == pytest.approx(0, abs=1e-9)
    assert T.expected_duplicate_share([1, 0, 0], 10) == pytest.approx(0.9)
