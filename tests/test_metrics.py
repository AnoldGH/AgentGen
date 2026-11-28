import numpy as np
import pandas as pd

import agentgen  # noqa: F401
from agentgen import metrics as M


def test_window_and_idc():
    t = np.arange(0, 1200, 1.0)  # perfectly regular: CV 0, IDC 0
    w = M.window_stats(t, 600)
    assert len(w) == 2 and np.allclose(w.rate, 1.0) and np.allclose(w.iat_cv, 0)
    assert M.idc(t, 10) == 0
    rng = np.random.default_rng(0)
    p = np.cumsum(rng.exponential(1.0, 20000))
    assert abs(M.idc(p, 10) - 1) < 0.15


def test_fit():
    rng = np.random.default_rng(1)
    f = M.fit_interarrival(rng.gamma(0.5, 2.0, 5000))
    assert f["best"] == "gamma" and abs(f["gamma"]["shape"] - 0.5) < 0.05


def test_skew():
    assert M.top_share([1] * 19 + [81], 0.05) == 81 / 100
    x, y = M.lorenz([1, 1, 2])
    assert y[-1] == 1 and y[1] == 0.25


def test_active_sessions_and_lag1_and_gaps():
    df = pd.DataFrame({"session_id": ["a", "a", "b"], "req_idx": [0, 1, 0], "t_abs": [0.0, 100.0, 50.0],
                       "latency_s": [10.0, 10.0, 10.0], "kind": ["user", "tool_result", "user"],
                       "gap_before_s": [np.nan, 90.0, np.nan], "in_tokens": [1, 2, 5]})
    a = M.active_sessions(df, step_s=10)
    assert a.set_index("t").active[50] == 2 and a.set_index("t").active[100] == 1
    a2 = M.active_sessions(df, step_s=10, idle_timeout_s=60)
    assert a2.set_index("t").active[80] == 0
    d = pd.DataFrame({"session_id": ["s"] * 6, "req_idx": range(6), "in_tokens": [1, 2, 3, 4, 5, 6]})
    assert M.lag1_autocorr(d) > 0.5
    g = M.gap_decomposition(df)
    assert g.loc["tool_result", "count"] == 1
