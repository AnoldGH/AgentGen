"""Optional compiled versions of the kernels of ``core`` (same inputs, same outputs).

Imported only when numba is installed; ``core`` falls back to its numpy kernels otherwise.
``validate.py`` runs both and compares them.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def lru_chain(sess, nb, rb, caps, nsess):
    m = len(sess)
    nc = len(caps)
    hit = np.zeros((nc, m), np.int64)
    count = np.zeros((nc, m + 1), np.int64)
    p = np.zeros(nc, np.int64)
    S = np.zeros(nc, np.int64)
    peak = np.zeros(nc, np.int64)
    prev = np.full(nsess, -1, np.int64)
    for i in range(m):
        s = sess[i]
        j = prev[s]
        n = nb[i]
        r = rb[i] if j >= 0 else 0
        for c in range(nc):
            if j >= 0 and j >= p[c]:
                hit[c, i] = r
                count[c, j] -= r
                S[c] += n - r
            else:
                S[c] += n
            count[c, i] = n
            while S[c] > caps[c] and p[c] <= i:
                S[c] -= count[c, p[c]]
                p[c] += 1
            if S[c] > peak[c]:
                peak[c] = S[c]
        prev[s] = i
    return hit, peak


@njit(cache=True)
def block_pass(ids, offs, t_look, t_end, ttls, caps, nkeys):
    m = len(offs) - 1
    nt = len(ttls)
    nc = len(caps)
    hit_t = np.zeros((nt + 1, m), np.int64)        # row nt = unbounded
    hit_c = np.zeros((nc, m), np.int64)
    last_t = np.full(nkeys, -np.inf)
    stamp = np.full(nkeys, -1, np.int64)
    count = np.zeros((nc, m + 1), np.int64)
    p = np.zeros(nc, np.int64)
    S = np.zeros(nc, np.int64)
    peak = np.zeros(nc, np.int64)
    sumd = np.zeros(nt + 1)
    cntd = np.zeros(nt + 1)
    for i in range(m):
        a, b = offs[i], offs[i + 1]
        nb = b - a
        if nb == 0:
            continue
        k = 0
        M = -np.inf
        done = False
        for j in range(a, b):
            lv = last_t[ids[j]]
            if lv == -np.inf:
                for kk in range(k, nt + 1):
                    hit_t[kk, i] = j - a
                done = True
                break
            age = t_look[i] - lv
            if age > M:
                M = age
                while k < nt and M > ttls[k]:
                    hit_t[k, i] = j - a
                    k += 1
        if not done:
            for kk in range(k, nt + 1):
                hit_t[kk, i] = nb
        for c in range(nc):
            h = nb
            pc = p[c]
            for j in range(a, b):
                if stamp[ids[j]] < pc:
                    h = j - a
                    break
            hit_c[c, i] = h
        nd = 0
        for j in range(a, b):
            x = ids[j]
            old = stamp[x]
            if old == i:
                continue
            lv = last_t[x]
            if lv > -np.inf:
                d = t_end[i] - lv
                if d < 0.0:
                    d = 0.0
                q = 0
                while q < nt and ttls[q] < d:
                    q += 1
                sumd[q] += d
                cntd[q] += 1.0
                if t_end[i] > lv:
                    last_t[x] = t_end[i]
            else:
                last_t[x] = t_end[i]
            for c in range(nc):
                if old >= p[c]:
                    count[c, old] -= 1
                else:
                    S[c] += 1
            stamp[x] = i
            nd += 1
        for c in range(nc):
            count[c, i] = nd
            while S[c] > caps[c] and p[c] <= i:
                S[c] -= count[c, p[c]]
                p[c] += 1
            if S[c] > peak[c]:
                peak[c] = S[c]
    nseen = 0
    for x in range(nkeys):
        if last_t[x] > -np.inf:
            nseen += 1
    bs = np.zeros(nt)
    for k in range(nt):
        s = 0.0
        for q in range(nt + 1):
            if q <= k:
                s += sumd[q]
            else:
                s += ttls[k] * cntd[q]
        bs[k] = s + ttls[k] * nseen
    return hit_t, hit_c, peak, bs, nseen
