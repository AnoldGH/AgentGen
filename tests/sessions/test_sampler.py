"""W2 sampler: replay at h = 0, validity constraints, weights, strata, likelihood."""
import numpy as np
import pandas as pd
import pytest

from agentgen.sessions import sampler as S
from agentgen.sessions.phi import FEATURES, TOOL_SHARE


def make_feats(n=400, seed=0):
    """Synthetic x_s rows with the structure of real ones (regimes, NaN pattern, constraints)."""
    r = np.random.default_rng(seed)
    size = r.lognormal(0, 1, n)                              # latent session size: couples the features
    turns = np.where(r.random(n) < 0.6, 1, 1 + r.poisson(2 * size) + 1).astype(float)
    single = r.random(n) < 0.1
    turns[single] = 1
    extra = np.where(r.random(n) < 0.15, 0, 1 + r.poisson(8 * size))
    calls = np.where(single, 1, turns + extra).astype(float)
    calls = np.where(~single & (calls == 1), 2, calls)       # a non-single session has >= 2 calls
    f = pd.DataFrame({"session_id": [f"s{i}" for i in range(n)], "turns": turns, "calls": calls})
    f["new_tokens_med"] = np.where(calls == 1, np.nan, r.lognormal(7, 1, n))
    f["first_prompt"] = np.rint(r.lognormal(9.5, 0.5, n) * size ** 0.3)
    f["out_tokens_med"] = r.lognormal(5, 1, n)
    f["tool_wait_med_s"] = np.where(calls == turns, np.nan, r.lognormal(-1, 1.5, n))
    f["human_pause_med_s"] = np.where(turns == 1, np.nan, r.lognormal(4.5, 1.2, n))
    lb = S.duration_lower_bound(calls, turns, f["tool_wait_med_s"], f["human_pause_med_s"])
    f["duration_s"] = lb + calls * r.lognormal(1.5, 0.7, n)
    sh = r.dirichlet(np.ones(len(TOOL_SHARE)) * 0.6, n) * (r.random((n, len(TOOL_SHARE))) < 0.6)
    sh[sh.sum(1) == 0, 1] = 1.0
    sh = sh / sh.sum(1, keepdims=True)
    sh[(r.random(n) < 0.1) | (calls == 1)] = np.nan
    for j, c in enumerate(TOOL_SHARE):
        f[c] = sh[:, j]
    f["compactions"] = np.where((calls >= 9) & (r.random(n) < 0.3), 1 + r.poisson(0.5, n), 0).astype(float)
    f["children"] = np.nan
    f["max_live_children"] = np.nan
    f["cacheable_share"] = np.where(calls == 1, 0.0, r.beta(8, 1.5, n))
    f["provider"] = (r.random(n) < 0.3).astype(float)
    f["total_tokens"] = np.where(calls == 1, f["first_prompt"] + f["out_tokens_med"],
                                 np.rint(calls * f["first_prompt"] * r.lognormal(0.5, 0.3, n)))
    f["client_id"] = [f"dev{i % 9}" for i in range(n)]
    return f[["session_id", "client_id", *FEATURES, "total_tokens"]]


@pytest.fixture(scope="module")
def feats():
    return make_feats()


def test_synthetic_rows_are_valid(feats):
    assert max(S.check_validity(feats).values()) == 0


def test_h0_is_replay(feats):
    s = S.fit_sampler(feats, k=10)
    for method in S.METHODS:
        x = s.sample(300, 3, h=0.0, method=method)
        want = feats.iloc[x["donor"].to_numpy()].reset_index(drop=True)
        pd.testing.assert_frame_equal(x[s.columns], want[s.columns], check_dtype=False)
        assert [p["row"] for p in x["provenance"]] == list(want["session_id"])
        assert all(p["h"] == 0.0 and p["method"] == method for p in x["provenance"])


def test_columns_and_provenance(feats):
    s = S.fit_sampler(feats, k=10, h=0.7)
    x = s.sample(50, 0)
    assert list(x.columns) == [*FEATURES, "total_tokens", "donor", "provenance"]
    p = x["provenance"].iloc[0]
    assert p["h"] == 0.7 and p["k"] == 10 and p["method"] == "knn_cov" and p["row"] in set(feats["session_id"])
    assert x["children"].isna().all() and x["max_live_children"].isna().all()


@pytest.mark.parametrize("method", S.METHODS)
@pytest.mark.parametrize("h", [0.3, 1.0, 5.0])
def test_samples_are_valid_and_keep_the_regime(feats, method, h):
    s = S.fit_sampler(feats, k=15)
    x = s.sample(3000, 1, h=h, method=method)
    assert max(S.check_validity(x).values()) == 0
    d = feats.iloc[x["donor"].to_numpy()].reset_index(drop=True)
    num = [c for c in FEATURES if c != "provider"] + ["total_tokens"]
    assert (x[num].isna().to_numpy() == d[num].isna().to_numpy()).all()          # NaN pattern inherited
    assert (x["provider"].to_numpy() == d["provider"].to_numpy()).all()          # categorical copied
    one = (d["calls"] == 1).to_numpy()
    assert (x.loc[one, "calls"] == 1).all() and (x.loc[~one, "calls"] >= 2).all()  # single-call regime kept
    assert (x.loc[one, ["turns", "compactions", "cacheable_share"]].to_numpy() == [1, 0, 0]).all()
    assert ((x["turns"] == 1) == (d["turns"] == 1)).all()
    assert ((x["calls"] == x["turns"]) == (d["calls"] == d["turns"])).all()
    assert ((x["compactions"] > 0) <= (d["compactions"] > 0)).all()             # compactions only where the donor has them
    sh, dsh = x[TOOL_SHARE].to_numpy(), d[TOOL_SHARE].to_numpy()
    assert (sh[dsh == 0] == 0).all()                                             # zero shares inherited
    ok = ~np.isnan(sh).any(1)
    assert np.allclose(sh[ok].sum(1), 1) and (sh[ok] >= 0).all()
    assert (x["calls"] == np.rint(x["calls"])).all() and (x["turns"] == np.rint(x["turns"])).all()
    assert (x.loc[one, "total_tokens"] == x.loc[one, "first_prompt"] + x.loc[one, "out_tokens_med"]).all()


def test_perturbation_is_new_and_seeded(feats):
    s = S.fit_sampler(feats, k=15, h=0.5)
    a, b, c = s.sample(500, 5), s.sample(500, 5), s.sample(500, 6)
    pd.testing.assert_frame_equal(a[s.columns], b[s.columns])
    assert not a[s.columns].equals(c[s.columns])
    d = feats.iloc[a["donor"].to_numpy()].reset_index(drop=True)
    multi = (d["calls"] > 1).to_numpy()
    assert (a.loc[multi, "duration_s"].to_numpy() != d.loc[multi, "duration_s"].to_numpy()).mean() > 0.99


def test_weights_steer_the_donors(feats):
    s = S.fit_sampler(feats, k=10, h=0.5)
    w = np.zeros(len(feats))
    w[:20] = 1.0
    w[0] = 20.0
    x = s.sample(4000, 2, weights=w)
    assert x["donor"].max() < 20
    assert abs((x["donor"] == 0).mean() - 20 / 39) < 0.03
    heavy = (feats["calls"] >= feats["calls"].quantile(0.8)).to_numpy().astype(float)
    x = s.sample(2000, 2, weights=heavy + 1e-9)
    assert x["calls"].median() > feats["calls"].median()
    for bad in (np.ones(3), -np.ones(len(feats)), np.zeros(len(feats))):
        with pytest.raises(ValueError):
            s.sample(5, 0, weights=bad)


def test_neighbours_stay_in_the_stratum(feats):
    s = S.fit_sampler(feats, k=8)
    i, j = np.nonzero(s.nbr >= 0)
    assert (s.stratum[i] == s.stratum[s.nbr[i, j]]).all()
    assert (s.nbr != np.arange(s.n)[:, None]).all()
    prov = feats["provider"].to_numpy()
    assert (prov[i] == prov[s.nbr[i, j]]).all()
    assert (s.nan[i] == s.nan[s.nbr[i, j]]).all()


def test_noise_follows_the_local_shape():
    """Two features on a curve: the local covariance moves samples along it, a global one does not."""
    r = np.random.default_rng(0)
    n = 1500
    calls = np.rint(np.exp(r.uniform(np.log(20), np.log(2000), n)))
    f = pd.DataFrame({"calls": calls, "turns": np.ones(n)})
    f["duration_s"] = np.exp((np.log(calls) - 5) ** 2) * 50 * np.exp(r.normal(0, 0.02, n))   # a parabola in log space
    off = {}
    for k in (20, n):
        x = S.fit_sampler(f, k=k, ridge=0.0).sample(4000, 1, h=1.0)
        off[k] = np.median(np.abs(np.log(x["duration_s"] / 50) - (np.log(x["calls"]) - 5) ** 2))
    assert off[20] < 0.1 < off[n]


def test_interpolation_stays_between_neighbours(feats):
    s = S.fit_sampler(feats, k=10)
    x = s.sample(3000, 0, h=1.0, method="interp")
    multi = x["calls"] > 1
    for c in ("first_prompt", "out_tokens_med"):
        assert x.loc[multi, c].max() <= feats[c].max() + 1 and x.loc[multi, c].min() >= feats[c].min() - 1
    y = s.sample(3000, 0, h=1.0, method="knn_cov")
    assert y["first_prompt"].max() > feats["first_prompt"].max() or y["first_prompt"].min() < feats["first_prompt"].min()


def test_heldout_likelihood_has_an_interior_maximum():
    tr, te = make_feats(600, 1), make_feats(300, 2)
    s = S.fit_sampler(tr, k=20)
    hs = [0.0, 0.02, 0.3, 1.0, 2.0, 30.0]
    ll = S.heldout_loglik(s, te, hs)
    assert ll["coverage"].iloc[0] > 0.95
    v = ll["ll"].to_numpy()
    assert v[0] == -np.inf and np.isfinite(v[1:]).all()
    best = int(np.argmax(v))
    assert 0 < best < len(hs) - 1 and v[1] < v[best] and v[-1] < v[best]


def test_select_bandwidth_folds_by_developer(feats):
    fold = S.developer_folds(feats["client_id"], n_folds=3, seed=0)
    assert set(fold) == {0, 1, 2}
    assert feats.assign(fold=fold).groupby("client_id")["fold"].nunique().max() == 1
    best, table = S.select_bandwidth(feats, hs=(0.3, 1.0, 3.0), ks=(5, 20), ridges=(0.1,), n_folds=3)
    assert best["h"] in (0.3, 1.0, 3.0) and best["k"] in (5, 20) and len(table) == 6
    assert best["ll"] == table["ll"].max()


def test_tiny_and_degenerate_inputs():
    f = make_feats(6, 3)
    x = S.fit_sampler(f, k=50).sample(200, 0, h=1.0)           # k larger than any stratum
    assert max(S.check_validity(x).values()) == 0
    one = f.iloc[[0]]
    x = S.fit_sampler(one, k=5).sample(10, 0, h=1.0)           # a single row: only the ridge moves it
    assert len(x) == 10 and max(S.check_validity(x).values()) == 0
    with pytest.raises(ValueError):
        S.fit_sampler(f, method="nope")


def test_tail_cap_limits_noise_of_isolated_rows(feats):
    f = pd.concat([feats, feats.iloc[[0]].assign(session_id="giant", calls=5e5, turns=1.0, duration_s=5e7,
                                                  total_tokens=5e11, provider=0.0)], ignore_index=True)
    f.loc[len(f) - 1, ["human_pause_med_s"]] = np.nan
    f.loc[len(f) - 1, ["new_tokens_med", "tool_wait_med_s", "cacheable_share"]] = [900.0, 1.0, 0.9]
    capped, free = S.fit_sampler(f, k=10, tail_cap=1.0), S.fit_sampler(f, k=10, tail_cap=None)
    assert free.gain is None and capped.gain.max() == 1.0 and (capped.gain > 0).all()
    assert capped.gain[-1] < 0.5 and np.median(capped.gain) > 0.9          # the isolated row gets little noise
    w = np.zeros(len(f))
    w[-1] = 1.0
    spread = [np.log(s.sample(2000, 0, h=1.0, weights=w)["calls"]).std() for s in (capped, free)]
    assert spread[0] < 0.6 * spread[1]
    pd.testing.assert_frame_equal(capped.sample(50, 1, h=0.0)[capped.columns], free.sample(50, 1, h=0.0)[free.columns])


def test_shrink_keeps_the_spread(feats):
    s = S.fit_sampler(feats, k=15, tail_cap=None)
    multi = feats["calls"] > 1
    base = np.log(feats.loc[multi, "first_prompt"]).std()
    plain = s.sample(6000, 0, h=3.0)
    shrunk = s.sample(6000, 0, h=3.0, shrink=True)
    sd = lambda x: np.log(x.loc[x["calls"] > 1, "first_prompt"] + 1).std()
    assert sd(shrunk) < 1.25 * base < sd(plain)
    assert max(S.check_validity(shrunk).values()) == 0
    assert shrunk["provenance"].iloc[0]["shrink"] is True
    ll = S.heldout_loglik(S.fit_sampler(feats, k=15, shrink=True), make_feats(200, 5), [0.5, 1.0, 50.0])
    assert np.isfinite(ll["ll"]).all()
