"""AgentGen v0 generator: composes skeleton, archetypes and timeline (G2-G5).

Feature switches (each ladder rung turns one on; ablations turn one off):

  archetypes   per-archetype skeletons (else one pooled skeleton)           G3+
  clients      N clients with archetype-scaled Pareto base rates, renewal
               (Gamma, archetype CV) session arrivals warped by rate(t)       G4+
               (else: Poisson session arrivals, one client per session)
  split_gaps   separate tool (intra-turn) and human (turn-start) gap laws    G5
  compaction   context compaction at a sampled context threshold             G5

``generate`` takes the ServeGen-style spec (n_sessions, duration, n_clients) and
returns a unified-schema frame (hash_ids left null: use
``common.iter_prefix_chains`` / ``writers.write_mooncake`` to materialise them).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import timeline as tl
from .archetypes import ArchetypeModel, session_features
from .common import finalize, prepare_real

LADDER = {
    "G2": dict(archetypes=False, clients=False, split_gaps=False, compaction=False),
    "G3": dict(archetypes=True, clients=False, split_gaps=False, compaction=False),
    "G4": dict(archetypes=True, clients=True, split_gaps=False, compaction=False),
    "G5": dict(archetypes=True, clients=True, split_gaps=True, compaction=True),
    # leave-one-out ablations of the full model
    "G5-arch": dict(archetypes=False, clients=True, split_gaps=True, compaction=True),
    "G5-clients": dict(archetypes=True, clients=False, split_gaps=True, compaction=True),
    "G5-gapsplit": dict(archetypes=True, clients=True, split_gaps=False, compaction=True),
    "G5-compact": dict(archetypes=True, clients=True, split_gaps=True, compaction=False),
}


@dataclass
class AgentGen:
    name: str
    archetypes: bool = True
    clients: bool = True
    split_gaps: bool = True
    compaction: bool = True
    unit: str = "user"
    k: int | None = None
    rate_bin_s: float = 3600.0

    @classmethod
    def level(cls, name: str, **kw) -> "AgentGen":
        return cls(name, **LADDER[name], **kw)

    def fit(self, train: pd.DataFrame, t0: float, duration_s: float,
            model: ArchetypeModel | None = None, seed: int = 0) -> "AgentGen":
        self.model = model or ArchetypeModel.fit(train, unit=self.unit, k=self.k, seed=seed)
        sf = self.model._sf if hasattr(self.model, "_sf") else session_features(prepare_real(train))
        self.profile = tl.fit_rate_profile(sf["t_start"].to_numpy(), t0, duration_s, self.rate_bin_s)
        counts = sf.groupby("client_id").size()
        scale = None
        if self.archetypes:  # alpha is fitted for the same archetype-scaled draw used in generate()
            c2a = sf.groupby("client_id")["cluster"].agg(lambda s: s.value_counts().index[0])                 if "cluster" in sf else None
            if c2a is not None:
                med = {int(n[1:]): a["median_sessions_per_user"] for n, a in self.model.archetypes.items()}
                scale = np.array([med.get(int(c2a[c]), 1.0) for c in counts.index])
        self.skew_fit = tl.fit_pareto_alpha_gini(counts.to_numpy(), scale, seed=seed)
        self.alpha = self.skew_fit["alpha"]
        return self

    def params(self) -> dict:
        return {"name": self.name, "archetypes": self.archetypes, "clients": self.clients,
                "split_gaps": self.split_gaps, "compaction": self.compaction,
                "pareto_alpha_sessions_per_user": self.alpha, "skew_fit": self.skew_fit, "rate_profile_bin_s": self.rate_bin_s}

    def generate(self, n_sessions: int, duration_s: float, n_clients: int, seed: int = 0,
                 t0: float = 0.0, slowdown: float = 1.0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        A = self.model.archetypes
        names = list(A)
        plan = []  # (archetype, client_id, t_start)
        if self.clients:
            ushare = np.array([A[n]["user_share"] for n in names])
            ushare = ushare / ushare.sum()
            arch_of = rng.choice(len(names), n_clients, p=ushare) if self.archetypes \
                else np.zeros(n_clients, int)
            scale = np.array([A[names[a]]["median_sessions_per_user"] for a in arch_of]) \
                if self.archetypes else None
            shares = tl.pareto_rates(n_clients, self.alpha, rng, scale)
            counts = tl.allocate_sessions(n_sessions, shares, rng)
            cv_pooled = self.model.timing["interarrival_cv_pooled"]
            for c, (a, m) in enumerate(zip(arch_of, counts)):
                cv = A[names[a]]["interarrival_cv"] if self.archetypes else cv_pooled
                for t in tl.client_session_starts(int(m), cv, rng, self.profile, duration_s):
                    plan.append((names[a] if self.archetypes else None, f"{self.name}-c{c}", t0 + t))
        else:
            starts = tl.poisson_starts(n_sessions, duration_s, rng, t0)
            sshare = np.array([A[n]["session_share"] for n in names])
            arch = rng.choice(len(names), n_sessions, p=sshare / sshare.sum())
            for i, t in enumerate(starts):
                plan.append((names[arch[i]] if self.archetypes else None, f"{self.name}-c{i}", t))
        rows = []
        for i, (a, cid, t) in enumerate(plan):
            sk = A[a]["skeleton"] if a is not None else self.model.pooled
            rows.extend(sk.sample_session(rng, session_id=f"{self.name}-s{i}", client_id=cid,
                                          t_start=float(t), split_gaps=self.split_gaps,
                                          compaction=self.compaction, slowdown=slowdown))
        # manifest: archetype assignment per session (design doc Sec. 4, stage 5)
        self.manifest = pd.DataFrame({"session_id": [f"{self.name}-s{i}" for i in range(len(plan))],
                                      "client_id": [p[1] for p in plan],
                                      "archetype": [p[0] for p in plan],
                                      "t_start": [p[2] for p in plan]})
        return finalize(rows, f"gen:{self.name}")
