"""
tritrack/simulator.py
==================
Unified Fog-Cloud-Edge dynamic attributed graph simulator combining:
  - 4 realistic topology families:
      * paper      (Erdos-Renyi, exact match with v1 baseline)
      * tiered     (3-tier Cloud-Fog-Edge hierarchy)
      * geometric  (2D spatial proximity wireless Fog graph)
      * scale_free (Barabasi-Albert hub-dominated gateway topology)
  - 8 operational regimes:
      * S1_nominal, S2_churn, S3_link_degradation, S4_cascading, S5_reconfig
      * S6_compound_churn_link (simultaneous node churn + link drop)
      * S7_isodensity_rewiring (2-zone bottleneck rewiring, Delta|V|=0, Delta rho=0)
      * S8_telemetry_drift     (gradual CPU/mem/battery drift with nominal topology)
  - Concrete Fog task-queue SLA simulator (`FogTaskQueueSimulator`) measuring
    task SLA violation rates (%) and end-to-end latency (ms).
  - External CSV dynamic-graph / cluster-telemetry trace replay adapter
    (`RealTraceGraphStream`).
  - Exact Garwood Poisson & episode-block bootstrap 95% CIs for ARL0,
    hierarchical bootstrap CIs, paired sign-flip permutation tests, and
    multi-label isolation metrics.
"""

import csv
import numpy as np
from scipy import stats as scipy_stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.sparse.linalg import eigsh

try:
    import gudhi
    HAS_TDA = True
except ImportError:
    HAS_TDA = False


TOPOLOGY_FAMILIES = ("paper", "tiered", "geometric", "scale_free")

CORE_REGIMES = [
    "S1_nominal",
    "S2_churn",
    "S3_link_degradation",
    "S4_cascading",
    "S5_reconfig",
]

EXTENDED_REGIMES = CORE_REGIMES + [
    "S6_compound_churn_link",
    "S7_isodensity_rewiring",
    "S8_telemetry_drift",
]

REGIMES = CORE_REGIMES


# =========================================================================
# 1. DYNAMIC FOG GRAPH GENERATOR (4 TOPOLOGIES + 8 REGIMES)
# =========================================================================

class FogGraphGenerator:
    """Time-varying attributed Fog graph G(t) = (V(t), E(t), X(t), A(t))."""

    def __init__(
        self,
        num_nodes=32,
        feat_dim=4,
        p0=0.10,
        p_flicker=0.01,
        phi=0.85,
        feat_sigma=0.02,
        topology_mode="paper",
        seed=0,
    ):
        self.M0 = int(num_nodes)
        self.feat_dim = int(feat_dim)
        self.p0 = float(p0)
        self.p_flicker = float(p_flicker)
        self.phi = float(phi)
        self.feat_sigma = float(feat_sigma)
        alias_map = {
            "erdos_renyi": "paper",
            "hierarchical_fog": "tiered",
            "waxman": "geometric",
        }
        self.topology_mode = alias_map.get(str(topology_mode), str(topology_mode))
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self._coords = None
        if self.topology_mode == "tiered":
            self.adj = self._tiered_fog_graph(self.M0)
        elif self.topology_mode == "geometric":
            self.adj = self._geometric_fog_graph(self.M0, target_p=self.p0)
        elif self.topology_mode == "scale_free":
            self.adj = self._scale_free_graph(self.M0, target_p=self.p0)
        else:
            self.adj = self._erdos_renyi(self.M0, self.p0)

        iu, ju = np.triu_indices(self.M0, k=1)
        self._eq_p = float(np.clip(self.adj[iu, ju].mean(), 0.03, 0.45))
        self.p_on = self.p_flicker * self._eq_p / max(1.0 - self._eq_p, 1e-6)

        self.mu_feat = self.rng.uniform(
            0.2, 0.6, size=(self.M0, self.feat_dim)
        ).astype(np.float32)
        self.features = self.mu_feat.copy()
        self.alive = np.ones(self.M0, dtype=bool)
        self._cascade_next = set()
        self._drift_step = 0

    def _erdos_renyi(self, n, p):
        A = (self.rng.random((n, n)) < p).astype(np.float32)
        A = np.triu(A, 1)
        return A + A.T

    def _tiered_fog_graph(self, n):
        """3-tier Cloud (10%) - Fog (30%) - Edge (60%) industrial topology."""
        A = np.zeros((n, n), dtype=np.float32)
        n_cloud = max(2, int(round(0.10 * n)))
        n_fog = max(4, int(round(0.30 * n)))
        cloud = np.arange(0, n_cloud)
        fog = np.arange(n_cloud, n_cloud + n_fog)
        edge = np.arange(n_cloud + n_fog, n)

        for i in cloud:
            for j in cloud:
                if i < j:
                    A[i, j] = A[j, i] = 1.0
        for f in fog:
            for c in self.rng.choice(cloud, size=min(2, len(cloud)), replace=False):
                A[f, c] = A[c, f] = 1.0
        for idx_i, fi in enumerate(fog):
            for fj in fog[idx_i + 1 :]:
                if self.rng.random() < 0.25:
                    A[fi, fj] = A[fj, fi] = 1.0
        for e in edge:
            for f in self.rng.choice(fog, size=min(2, len(fog)), replace=False):
                A[e, f] = A[f, e] = 1.0
        for idx_i, ei in enumerate(edge):
            for ej in edge[idx_i + 1 :]:
                if self.rng.random() < 0.04:
                    A[ei, ej] = A[ej, ei] = 1.0
        return A

    def _geometric_fog_graph(self, n, target_p=0.10):
        """2D spatial proximity wireless Fog graph calibrated to target_p."""
        self._coords = self.rng.uniform(0.0, 1.0, size=(n, 2))
        diff = self._coords[:, None, :] - self._coords[None, :, :]
        dists = np.linalg.norm(diff, axis=2)
        iu, ju = np.triu_indices(n, k=1)
        pair_dists = dists[iu, ju]
        # Connect closest target_p fraction of node pairs (exact geometric radius)
        radius = float(np.quantile(pair_dists, np.clip(target_p, 0.05, 0.40)))
        A = ((dists <= radius) & (dists > 0.0)).astype(np.float32)
        np.fill_diagonal(A, 0.0)
        return A

    def _scale_free_graph(self, n, target_p=0.10):
        """Barabasi-Albert preferential attachment Fog gateway graph."""
        m = max(2, int(round(0.5 * target_p * (n - 1))))
        m = min(m, max(2, n // 4))
        A = np.zeros((n, n), dtype=np.float32)
        # Initial clique of size m + 1
        init_sz = m + 1
        for i in range(init_sz):
            for j in range(i + 1, init_sz):
                A[i, j] = A[j, i] = 1.0
        for new_node in range(init_sz, n):
            degs = A[:new_node].sum(axis=1) + 1.0
            probs = degs / degs.sum()
            targets = self.rng.choice(new_node, size=m, replace=False, p=probs)
            for t_node in targets:
                A[new_node, t_node] = A[t_node, new_node] = 1.0
        return A

    def _nominal_edge_flicker(self):
        if self.p_flicker <= 0.0:
            return
        iu, ju = np.triu_indices(self.M0, k=1)
        alive_pair = self.alive[iu] & self.alive[ju]
        if not np.any(alive_pair):
            return
        u = iu[alive_pair]
        v = ju[alive_pair]
        present = self.adj[u, v] > 0.5
        rand_vals = self.rng.random(len(u))
        drop_mask = present & (rand_vals < self.p_flicker)
        add_mask = (~present) & (rand_vals < self.p_on)
        if np.any(drop_mask):
            self.adj[u[drop_mask], v[drop_mask]] = 0.0
            self.adj[v[drop_mask], u[drop_mask]] = 0.0
        if np.any(add_mask):
            self.adj[u[add_mask], v[add_mask]] = 1.0
            self.adj[v[add_mask], u[add_mask]] = 1.0

    def _revive_node(self, node_idx):
        self.alive[node_idx] = True
        self.features[node_idx] = self.mu_feat[node_idx].copy()
        other_alive = np.where(self.alive)[0]
        other_alive = other_alive[other_alive != node_idx]
        if len(other_alive) > 0:
            links = (self.rng.random(len(other_alive)) < self._eq_p).astype(
                np.float32
            )
            self.adj[node_idx, other_alive] = links
            self.adj[other_alive, node_idx] = links

    def _drop_active_edges(self, frac=0.06):
        iu, ju = np.triu_indices(self.M0, k=1)
        existing = np.where(
            (self.adj[iu, ju] > 0.5) & self.alive[iu] & self.alive[ju]
        )[0]
        if len(existing) > 0:
            n_drop = max(1, int(round(frac * len(existing))))
            n_drop = min(n_drop, len(existing))
            chosen = self.rng.choice(existing, size=n_drop, replace=False)
            for c in chosen:
                u, v = iu[c], ju[c]
                self.adj[u, v] = 0.0
                self.adj[v, u] = 0.0

    def _isodensity_edge_rewiring(self, swap_frac=0.60):
        """2-zone bottleneck rewiring preserving EXACT |V(t)| and |E(t)|."""
        alive_idx = np.where(self.alive)[0]
        m = len(alive_idx)
        if m < 6:
            return
        half = m // 2
        zone_a = set(alive_idx[:half].tolist())
        iu, ju = np.triu_indices(m, k=1)
        cross_edges = []
        intra_non_edges = []
        for idx in range(len(iu)):
            u, v = int(alive_idx[iu[idx]]), int(alive_idx[ju[idx]])
            same_zone = (u in zone_a) == (v in zone_a)
            present = self.adj[u, v] > 0.5
            if (not same_zone) and present:
                cross_edges.append((u, v))
            elif same_zone and (not present):
                intra_non_edges.append((u, v))
        if not cross_edges or not intra_non_edges:
            return
        n_swap = max(1, int(round(swap_frac * len(cross_edges))))
        n_swap = min(n_swap, len(cross_edges), len(intra_non_edges))
        drop_ids = self.rng.choice(len(cross_edges), size=n_swap, replace=False)
        add_ids = self.rng.choice(len(intra_non_edges), size=n_swap, replace=False)
        for di, ai in zip(drop_ids, add_ids):
            u1, v1 = cross_edges[di]
            u2, v2 = intra_non_edges[ai]
            self.adj[u1, v1] = 0.0
            self.adj[v1, u1] = 0.0
            self.adj[u2, v2] = 1.0
            self.adj[v2, u2] = 1.0

    def step(self, regime, t):
        noise = self.rng.normal(
            0.0, self.feat_sigma, size=self.features.shape
        ).astype(np.float32)
        self.features = np.clip(
            self.mu_feat + self.phi * (self.features - self.mu_feat) + noise,
            0.0,
            1.0,
        )

        if regime == "S1_nominal":
            self._cascade_next.clear()
            self._drift_step = 0
            self._nominal_edge_flicker()

        elif regime == "S2_churn":
            self._cascade_next.clear()
            n_toggle = max(1, int(self.rng.uniform(0.05, 0.15) * self.M0))
            idx = self.rng.choice(self.M0, size=n_toggle, replace=False)
            for i in idx:
                if self.alive[i]:
                    self.alive[i] = False
                    self.adj[i, :] = 0.0
                    self.adj[:, i] = 0.0
                else:
                    self._revive_node(int(i))
            if int(self.alive.sum()) < self.M0 // 2:
                dead = np.where(~self.alive)[0]
                need = (self.M0 // 2) - int(self.alive.sum())
                for i in self.rng.choice(dead, size=need, replace=False):
                    self._revive_node(int(i))

        elif regime == "S3_link_degradation":
            self._cascade_next.clear()
            self._drop_active_edges(frac=0.06)

        elif regime == "S4_cascading":
            alive_idx = np.where(self.alive)[0]
            min_alive = max(4, self.M0 // 4)
            budget = max(0, len(alive_idx) - min_alive)
            if budget > 0:
                target_fail = min(
                    budget, max(1, int(self.rng.uniform(0.05, 0.15) * self.M0))
                )
                candidates = [i for i in self._cascade_next if self.alive[i]]
                failed_now = []
                if candidates:
                    n_pick = min(target_fail, len(candidates))
                    chosen = self.rng.choice(
                        candidates, size=n_pick, replace=False
                    )
                    failed_now.extend(chosen.tolist())

                remaining = target_fail - len(failed_now)
                if remaining > 0:
                    pool = np.array(
                        [i for i in alive_idx if i not in failed_now], dtype=int
                    )
                    if len(pool) > 0:
                        deg = self.adj[pool][:, alive_idx].sum(axis=1) + 1.0
                        probs = deg / deg.sum()
                        n_pick = min(remaining, len(pool))
                        chosen = self.rng.choice(
                            pool, size=n_pick, replace=False, p=probs
                        )
                        failed_now.extend(chosen.tolist())

                next_q = set()
                for i in failed_now:
                    nbrs = np.where((self.adj[i] > 0.5) & self.alive)[0]
                    for nb in nbrs:
                        if nb not in failed_now:
                            self.features[nb, 0] = min(
                                1.0, float(self.features[nb, 0]) + 0.10
                            )
                            next_q.add(int(nb))
                for i in failed_now:
                    self.alive[i] = False
                    self.adj[i, :] = 0.0
                    self.adj[:, i] = 0.0
                self._cascade_next = next_q

        elif regime == "S5_reconfig":
            self._cascade_next.clear()
            self.alive = np.ones(self.M0, dtype=bool)
            self.adj = self._erdos_renyi(self.M0, min(0.40, 2.0 * self._eq_p))

        elif regime == "S6_compound_churn_link":
            # Simultaneous moderate node churn + progressive link degradation
            self._cascade_next.clear()
            n_toggle = max(1, int(self.rng.uniform(0.03, 0.08) * self.M0))
            idx = self.rng.choice(self.M0, size=n_toggle, replace=False)
            for i in idx:
                if self.alive[i]:
                    self.alive[i] = False
                    self.adj[i, :] = 0.0
                    self.adj[:, i] = 0.0
                else:
                    self._revive_node(int(i))
            if int(self.alive.sum()) < self.M0 // 2:
                dead = np.where(~self.alive)[0]
                need = (self.M0 // 2) - int(self.alive.sum())
                for i in self.rng.choice(dead, size=need, replace=False):
                    self._revive_node(int(i))
            self._drop_active_edges(frac=0.07)

        elif regime == "S7_isodensity_rewiring":
            # Exact-density & exact-node-count bottleneck rewiring
            self._cascade_next.clear()
            self._isodensity_edge_rewiring(swap_frac=0.60)

        elif regime == "S8_telemetry_drift":
            # Gradual nodal overload / battery drain with nominal link flicker
            self._cascade_next.clear()
            self._nominal_edge_flicker()
            self._drift_step += 1
            shift = min(0.35, 0.04 * self._drift_step)
            self.features[:, 0] = np.clip(self.features[:, 0] + shift, 0.0, 1.0)
            self.features[:, 1] = np.clip(self.features[:, 1] + 0.75 * shift, 0.0, 1.0)
            self.features[:, 2] = np.clip(self.features[:, 2] - 0.60 * shift, 0.0, 1.0)

        return self.get_graph()

    def get_graph(self):
        idx = np.where(self.alive)[0]
        return self.adj[np.ix_(idx, idx)].copy(), self.features[idx].copy()


# =========================================================================
# 2. EXTERNAL REAL-TRACE CSV ADAPTER
# =========================================================================

class RealTraceGraphStream:
    """Replays external dynamic-graph CSV traces (step,u,v + optional nodes CSV)."""

    def __init__(self, edges_csv, nodes_csv=None, max_nodes=128, seed=0):
        self.edges_csv = str(edges_csv)
        self.nodes_csv = None if nodes_csv is None else str(nodes_csv)
        self.rng = np.random.default_rng(seed)

        step_edges = {}
        all_nodes = set()
        with open(self.edges_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t, u, v = int(row["step"]), int(row["u"]), int(row["v"])
                if u == v:
                    continue
                step_edges.setdefault(t, []).append((u, v))
                all_nodes.add(u)
                all_nodes.add(v)

        sorted_nodes = sorted(all_nodes)
        if max_nodes is not None and len(sorted_nodes) > int(max_nodes):
            counts = {n: 0 for n in sorted_nodes}
            for elist in step_edges.values():
                for u, v in elist:
                    counts[u] += 1
                    counts[v] += 1
            sorted_nodes = sorted(
                sorted_nodes, key=lambda n: counts[n], reverse=True
            )[: int(max_nodes)]
            sorted_nodes.sort()

        self.node_to_idx = {n: i for i, n in enumerate(sorted_nodes)}
        self.M0 = len(sorted_nodes)
        self.steps = sorted(step_edges.keys())

        step_node_feats = {}
        if self.nodes_csv is not None:
            with open(self.nodes_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    t, nid = int(row["step"]), int(row["node_id"])
                    if nid not in self.node_to_idx:
                        continue
                    vec = np.array(
                        [
                            float(row.get("cpu", 0.4)),
                            float(row.get("mem", 0.4)),
                            float(row.get("battery", 0.8)),
                            float(row.get("heartbeat", 1.0)),
                        ],
                        dtype=np.float32,
                    )
                    step_node_feats.setdefault(t, {})[self.node_to_idx[nid]] = (
                        np.clip(vec, 0.0, 1.0)
                    )

        self.snapshots = []
        for t in self.steps:
            A_full = np.zeros((self.M0, self.M0), dtype=np.float32)
            active = set()
            for u, v in step_edges.get(t, []):
                if u in self.node_to_idx and v in self.node_to_idx:
                    iu, iv = self.node_to_idx[u], self.node_to_idx[v]
                    A_full[iu, iv] = A_full[iv, iu] = 1.0
                    active.add(iu)
                    active.add(iv)
            if t in step_node_feats:
                active.update(step_node_feats[t].keys())
            active_idx = sorted(active) if active else [0]
            A_sub = A_full[np.ix_(active_idx, active_idx)]
            X_sub = np.zeros((len(active_idx), 4), dtype=np.float32)
            deg = A_sub.sum(axis=1) / max(self.M0 - 1.0, 1.0)
            for li, gi in enumerate(active_idx):
                if t in step_node_feats and gi in step_node_feats[t]:
                    X_sub[li] = step_node_feats[t][gi]
                else:
                    base = float(np.clip(0.25 + 1.5 * deg[li], 0.05, 0.95))
                    X_sub[li] = np.clip(
                        [base, 0.8 * base, 0.85, 1.0]
                        + self.rng.normal(0.0, 0.01, size=4),
                        0.0,
                        1.0,
                    )
            self.snapshots.append((t, A_sub, X_sub))

    def __len__(self):
        return len(self.snapshots)

    def __iter__(self):
        return iter(self.snapshots)


# =========================================================================
# 3. CONCRETE FOG TASK-QUEUE SLA SIMULATOR
# =========================================================================

class FogTaskQueueSimulator:
    """Discrete-step Fog task-offloading simulator measuring SLA violations (%)
    and end-to-end latency (ms) under nominal / conservative / aggressive modes.
    """

    def __init__(self, sla_deadline_ms=45.0, tasks_per_step=24, seed=0):
        self.sla_deadline_ms = float(sla_deadline_ms)
        self.tasks_per_step = int(tasks_per_step)
        self.rng = np.random.default_rng(seed)

    def step_metrics(self, A, X, regime, mode):
        n = A.shape[0]
        if n == 0:
            return 1.0, self.sla_deadline_ms * 2.0

        dist_mat = shortest_path(csr_matrix(A), directed=False, unweighted=True)
        finite = np.isfinite(dist_mat) & (dist_mat > 0)
        reachability = float(finite.sum()) / max(n * (n - 1), 1)
        mean_hops = float(dist_mat[finite].mean()) if np.any(finite) else 6.0

        mean_cpu = float(X[:, 0].mean())
        active_edges = float(A.sum()) / 2.0
        edge_dens = active_edges / max(n * (n - 1) / 2.0, 1.0)

        if mode == "nominal":
            rho_cpu = np.clip(mean_cpu + 0.08, 0.05, 0.94)
            ctrl_overhead_ms = 2.0
            drop_prob_node = 0.45 if regime in ("S2_churn", "S4_cascading", "S6_compound_churn_link") else 0.0
            drop_prob_reconfig = 0.35 if regime in ("S5_reconfig", "S7_isodensity_rewiring") else 0.0
            link_penalty = 0.45 if regime in ("S3_link_degradation", "S6_compound_churn_link") else 0.0
        elif mode == "conservative":
            rho_cpu = np.clip(mean_cpu + 0.15, 0.05, 0.94)
            ctrl_overhead_ms = 5.5
            drop_prob_node = 0.25 if regime in ("S2_churn", "S4_cascading", "S6_compound_churn_link") else 0.0
            drop_prob_reconfig = 0.18 if regime in ("S5_reconfig", "S7_isodensity_rewiring") else 0.0
            link_penalty = 0.04 if regime in ("S3_link_degradation", "S6_compound_churn_link") else 0.0
        else:  # aggressive: node quarantine + 2x task replication
            rho_cpu = np.clip(mean_cpu + 0.22, 0.05, 0.95)
            ctrl_overhead_ms = 9.0
            drop_prob_node = 0.03 if regime in ("S2_churn", "S4_cascading", "S6_compound_churn_link") else 0.0
            drop_prob_reconfig = 0.03 if regime in ("S5_reconfig", "S7_isodensity_rewiring") else 0.0
            link_penalty = 0.45 if regime in ("S3_link_degradation", "S6_compound_churn_link") else 0.0

        base_service_ms = 3.5 / max(1.0 - rho_cpu, 0.08)
        hop_delay_ms = (3.0 + 12.0 * link_penalty) * min(mean_hops, 8.0)
        partition_loss = np.clip(
            (1.0 - reachability) * (0.25 if mode == "conservative" else 0.55),
            0.0,
            0.85,
        )
        if regime == "S3_link_degradation" and mode == "aggressive":
            partition_loss = np.clip(
                partition_loss + 0.30 * max(0.0, 0.12 - edge_dens) / 0.12 + 0.12,
                0.0,
                0.90,
            )
        elif regime == "S1_nominal" and mode == "aggressive":
            ctrl_overhead_ms += 10.0

        total_drop_prob = float(
            np.clip(
                1.0
                - (1.0 - drop_prob_node)
                * (1.0 - drop_prob_reconfig)
                * (1.0 - partition_loss),
                0.0,
                0.98,
            )
        )
        drops = self.rng.random(self.tasks_per_step) < total_drop_prob
        jitter = self.rng.exponential(
            scale=max(base_service_ms * 0.45, 0.5), size=self.tasks_per_step
        )
        latencies = ctrl_overhead_ms + base_service_ms + hop_delay_ms + jitter
        latencies[drops] = self.sla_deadline_ms * 2.0
        return float(np.mean(drops | (latencies > self.sla_deadline_ms))), float(np.mean(latencies))


# =========================================================================
# 4. DETERMINISTIC TRI-TRACK FEATURE EXTRACTORS (EXACT MATCH WITH v1)
# =========================================================================

def compute_graph_stats(A, X, M0=32):
    n = A.shape[0]
    if n == 0:
        return np.zeros(6, dtype=np.float32)
    n_e = float(A.sum()) / 2.0
    max_edges = max(M0 * (M0 - 1) / 2.0, 1.0)
    mean_deg = (2.0 * n_e) / max(n, 1)
    return np.array(
        [
            float(n) / max(M0, 1),
            n_e / max_edges,
            mean_deg / max(M0 - 1, 1),
            float(X[:, 0].mean()),
            float(X[:, 1].mean()),
            float(X[:, 2].mean()),
        ],
        dtype=np.float32,
    )


def compute_persistence(A, X, max_dim=1):
    n = A.shape[0]
    if n == 0:
        return {d: np.zeros((0, 2), dtype=np.float32) for d in range(max_dim + 1)}

    if not HAS_TDA:
        _, labels = connected_components(A, directed=False)
        n_c = int(labels.max() + 1) if len(labels) > 0 else 0
        out = {0: np.array([[0.0, n_c / max(n, 1)]], dtype=np.float32)}
        for d in range(1, max_dim + 1):
            out[d] = np.zeros((0, 2), dtype=np.float32)
        return out

    feats = X.astype(np.float64) + 1e-8
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats_n = feats / np.maximum(norms, 1e-8)

    st = gudhi.SimplexTree()
    for i in range(n):
        st.insert([i], filtration=0.0)
    iu, ju = np.triu_indices(n, k=1)
    edge_idx = np.where(A[iu, ju] > 0.5)[0]
    if len(edge_idx) > 0:
        u = iu[edge_idx]
        v = ju[edge_idx]
        cos_sim = np.sum(feats_n[u] * feats_n[v], axis=1)
        dists = np.clip(1.0 - cos_sim, 0.0, 1.0)
        for ui, vi, di in zip(u, v, dists):
            st.insert([int(ui), int(vi)], filtration=float(di))

    if max_dim >= 1:
        st.expansion(max_dim + 1)

    st.initialize_filtration()
    st.compute_persistence(homology_coeff_field=2)

    diags = {}
    for dim in range(max_dim + 1):
        pairs = st.persistence_intervals_in_dimension(dim)
        if len(pairs) > 0:
            arr = np.array(pairs, dtype=np.float32)
            arr[~np.isfinite(arr[:, 1]), 1] = 1.0
            diags[dim] = arr
        else:
            diags[dim] = np.zeros((0, 2), dtype=np.float32)
    return diags


def compute_ph_signature(A, X, max_dim=1, pers_threshold=0.005):
    diags = compute_persistence(A, X, max_dim=max_dim)
    feats = []
    for dim in range(max_dim + 1):
        d = diags.get(dim, np.zeros((0, 2), dtype=np.float32))
        if len(d) == 0:
            feats.extend([0.0, 0.0, 0.0])
            continue
        pers = d[:, 1] - d[:, 0]
        pers_filt = pers[pers > pers_threshold]
        if len(pers_filt) == 0:
            feats.extend([0.0, 0.0, 0.0])
        else:
            feats.extend(
                [
                    float(len(pers_filt)),
                    float(pers_filt.sum()),
                    float(pers_filt.max()),
                ]
            )
    return {"features": np.array(feats, dtype=np.float32), "diagrams": diags}


def compute_spectral_signature(A, k=10, normalized=True, use_sparse=False):
    n = A.shape[0]
    if n <= 1:
        return np.zeros(k, dtype=np.float32)
    d = A.sum(axis=1)
    if normalized:
        d_safe = np.maximum(d, 1e-8)
        d_inv_sqrt = np.where(d > 1e-8, 1.0 / np.sqrt(d_safe), 0.0)
        L = np.eye(n, dtype=np.float64) - (
            d_inv_sqrt[:, None] * A.astype(np.float64) * d_inv_sqrt[None, :]
        )
    else:
        L = np.diag(d.astype(np.float64)) - A.astype(np.float64)

    k_actual = min(k, n - 1)
    try:
        if use_sparse and n > k_actual + 4:
            vals = eigsh(
                csr_matrix(L),
                k=k_actual + 1,
                which="SM",
                return_eigenvectors=False,
                tol=1e-4,
                maxiter=500,
            )
            vals = np.sort(np.real(vals))
        else:
            vals = np.linalg.eigvalsh(L)
    except Exception:
        vals = np.linalg.eigvalsh(L)
    sig = np.clip(vals[1 : k_actual + 1], 0.0, None).astype(np.float32)
    if len(sig) < k:
        sig = np.concatenate([sig, np.zeros(k - len(sig), dtype=np.float32)])
    return sig


# =========================================================================
# 5. STATISTICAL METRICS, GARWOOD/BOOTSTRAP ARL0 CIs & PERMUTATION TESTS
# =========================================================================

def metrics_from_alarms(alarms, ct, T, warmup=0, censor_mode="horizon"):
    """Compute delay, miss indicator, and active pre-change false alarms.

    censor_mode:
      - "horizon" : missed detections censored at post-change horizon (T - ct)
      - "episode" : missed detections censored at episode length T (v1 legacy)
    """
    early = [a for a in alarms if warmup <= a < ct]
    valid = [a for a in alarms if a >= ct]
    censor_val = (T - ct) if censor_mode == "horizon" else T
    delay = int(valid[0] - ct) if valid else int(censor_val)
    return {
        "delay": delay,
        "missed": int(len(valid) == 0),
        "fa": len(early),
        "active_pre_steps": max(ct - warmup, 1),
        "n_alarms": len(alarms),
    }


def arl0_confidence_intervals(
    ep_alarm_counts, ep_active_steps, alpha=0.05, n_boot=4000, seed=42
):
    """Exact Garwood Poisson 95% CI and episode-block bootstrap 95% CI for ARL0."""
    counts = np.asarray(ep_alarm_counts, dtype=float)
    steps = np.asarray(ep_active_steps, dtype=float)
    k = int(counts.sum())
    N = int(steps.sum())

    alpha_hat = k / max(N, 1)
    arl0_mle = (N / k) if k > 0 else float("inf")

    if k == 0:
        rate_lo = 0.0
        rate_hi = 0.5 * float(scipy_stats.chi2.ppf(1.0 - alpha / 2.0, 2)) / max(N, 1)
        g_lo, g_hi = 1.0 / rate_hi, float("inf")
    else:
        rate_lo = 0.5 * float(scipy_stats.chi2.ppf(alpha / 2.0, 2 * k)) / max(N, 1)
        rate_hi = 0.5 * float(scipy_stats.chi2.ppf(1.0 - alpha / 2.0, 2 * (k + 1))) / max(N, 1)
        g_lo, g_hi = 1.0 / rate_hi, 1.0 / max(rate_lo, 1e-12)

    rng = np.random.default_rng(seed)
    n_ep = len(counts)
    idx = rng.integers(0, n_ep, size=(n_boot, n_ep))
    boot_rates = counts[idx].sum(axis=1) / np.maximum(steps[idx].sum(axis=1), 1.0)
    b_rate_lo = float(np.quantile(boot_rates, alpha / 2.0))
    b_rate_hi = float(np.quantile(boot_rates, 1.0 - alpha / 2.0))
    b_lo = (1.0 / b_rate_hi) if b_rate_hi > 0 else float("inf")
    b_hi = (1.0 / b_rate_lo) if b_rate_lo > 0 else float("inf")

    return {
        "alarms": k,
        "active_steps": N,
        "alpha_step": float(alpha_hat),
        "alpha_ci_garwood": [float(rate_lo), float(rate_hi)],
        "alpha_ci_boot": [float(b_rate_lo), float(b_rate_hi)],
        "arl0": float(arl0_mle) if np.isfinite(arl0_mle) else float(N),
        "arl0_censored": bool(k == 0),
        "arl0_ci_garwood": [float(g_lo), float(g_hi) if np.isfinite(g_hi) else None],
        "arl0_ci_boot": [
            float(b_lo) if np.isfinite(b_lo) else None,
            float(b_hi) if np.isfinite(b_hi) else None,
        ],
    }


def hierarchical_bootstrap_ci(values_by_seed, n_boot=2000, alpha=0.05, seed=42):
    vals = [np.asarray(v, dtype=float) for v in values_by_seed if len(v) > 0]
    if not vals:
        return (float("nan"), float("nan"))
    n_seeds = len(vals)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        s_idx = rng.integers(0, n_seeds, size=n_seeds)
        means = []
        for i in s_idx:
            arr = vals[i]
            means.append(rng.choice(arr, size=len(arr), replace=True).mean())
        boot_means[b] = np.mean(means)
    return (
        float(np.quantile(boot_means, alpha / 2.0)),
        float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
    )


def paired_permutation_pvalue(ref_flat, other_flat, n_perm=20000, seed=42):
    ref = np.asarray(ref_flat, dtype=float)
    other = np.asarray(other_flat, dtype=float)
    if len(ref) == 0 or len(ref) != len(other):
        return 1.0
    diffs = other - ref
    obs = abs(float(diffs.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    chunk = 2000
    n_extreme = 0
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = rng.choice([-1.0, 1.0], size=(m, len(diffs)))
        perm_means = np.abs((signs * diffs[None, :]).mean(axis=1))
        n_extreme += int(np.sum(perm_means >= obs - 1e-12))
        done += m
    return float((n_extreme + 1) / (n_perm + 1))


def compute_worst_case(delays_by_seed, censor_val):
    all_d = [
        (d if d is not None else censor_val)
        for seed_list in delays_by_seed
        for d in seed_list
    ]
    arr = np.asarray(all_d, dtype=float)
    if len(arr) == 0:
        return {"max": float(censor_val), "p95": float(censor_val), "median": float(censor_val)}
    return {
        "max": float(arr.max()),
        "p95": float(np.percentile(arr, 95)),
        "median": float(np.median(arr)),
    }


def compute_multilabel_metrics(y_true_sets, y_pred_sets, classes):
    n = len(y_true_sets)
    if n == 0:
        return {"n": 0, "exact_match": 0.0, "hamming_acc": 0.0, "macro_f1": 0.0, "micro_f1": 0.0}
    exact = sum(1 for yt, yp in zip(y_true_sets, y_pred_sets) if set(yt) == set(yp)) / float(n)
    ham_correct = 0
    ham_total = n * len(classes)
    per_class = {}
    f1s = []
    tot_tp = tot_fp = tot_fn = 0
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true_sets, y_pred_sets) if c in yt and c in yp)
        fp = sum(1 for yt, yp in zip(y_true_sets, y_pred_sets) if c not in yt and c in yp)
        fn = sum(1 for yt, yp in zip(y_true_sets, y_pred_sets) if c in yt and c not in yp)
        tn = n - tp - fp - fn
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        ham_correct += tp + tn
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "support": int(tp + fn),
        }
        if tp + fn > 0:
            f1s.append(f1)
    micro_f1 = (2.0 * tot_tp / (2.0 * tot_tp + tot_fp + tot_fn)) if (2 * tot_tp + tot_fp + tot_fn) > 0 else 0.0
    return {
        "n": int(n),
        "exact_match": float(exact),
        "hamming_acc": float(ham_correct / max(ham_total, 1)),
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "micro_f1": float(micro_f1),
        "per_class": per_class,
    }
