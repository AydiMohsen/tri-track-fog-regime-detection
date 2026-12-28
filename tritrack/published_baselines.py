"""
tritrack/published_baselines.py
==================
Extra per-step quantities, computed on exactly the same episodes as the
cached Tri-track features (same generator, same seeds, same burn-in as
revision_lib.simulate_episode), for the baselines and the operational
evaluation of the JNSM revision:

  sword  (T, 10)  Chebyshev moments of the normalised Laplacian, Hutchinson
                  estimator with 16 Rademacher probes (baselines_clean.SWORDDetector).
  lad    (T, 10)  10 largest singular values of the unnormalised Laplacian
                  D - A (LAD, Huang et al. 2020), zero-padded.
  tel    (T, 16)  node-telemetry summaries: mean, std, min, max of each of
                  the 4 node features over the live nodes.
  gnn    (T, 16)  latent of a FairSTGNNEncoder (baselines_clean) trained on
                  this generator (train_gnn_paper).
  queue  (T, 3, 2) FogTaskQueueSimulator (SLA violation share, mean latency
                  in ms) for the modes nominal / conservative / aggressive,
                  under the true regime of step t; common random numbers
                  across modes. Only for change episodes.

Detectors (vectorised over episodes, thresholds calibrated with
revision_lib.calibrate_thresholds):
  SWORD      L1 distance between the mean moments of the last two 15-step
             windows; buffer reset after an alarm (as SWORDDetector).
  LAD        1 - |u . s_t| with u the principal left singular vector of the
             last w unit-norm spectra (w = 5 and 10), score = max of the two.
  PCA-T2/SPE telemetry: PCA fitted on calibration (90 % variance),
             score = T2/k + SPE/mean(SPE_cal), EWMA-smoothed (lambda 0.1).
  GNN        EWMA-CUSUM on the GNN latent (same kappa rule as the tracks).
"""

import os
from multiprocessing import Pool

import numpy as np

from tritrack.baselines import SCHEDULER_COST_TABLE
from tritrack.simulator import FogTaskQueueSimulator
from tritrack.calibration import GradedFogGraphGenerator

MODES = ("nominal", "conservative", "aggressive")
REGIMES = list(SCHEDULER_COST_TABLE.keys())
_GNN = {"enc": None, "path": None}


# -------------------------------------------------------------------------
# GNN
# -------------------------------------------------------------------------

def train_gnn_paper(path, seed=0, M=32, n_episodes=80, seq_len=30, epochs=5, lr=2e-3):
    """Same procedure as baselines_clean.train_fair_gnn, on the generator used
    here (paper topology); training seeds 900000+ (disjoint from test)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from tritrack.legacy_v1_baselines import FairSTGNNEncoder

    if os.path.exists(path):
        return path
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = FairSTGNNEncoder(feat_dim=4, hidden=32, latent=16, layers=2, M0=M)
    clf = nn.Linear(enc.latent, len(REGIMES))
    opt = torch.optim.Adam(list(enc.parameters()) + list(clf.parameters()), lr=lr)
    enc.train()
    for _ in range(epochs):
        for _ in range(n_episodes):
            gen = GradedFogGraphGenerator(M, topology_mode="paper", seed=900000 + int(rng.integers(0, 10**6)))
            regime = str(rng.choice(REGIMES))
            target = torch.tensor([REGIMES.index(regime)], dtype=torch.long)
            enc.reset()
            opt.zero_grad()
            if regime != "S1_nominal" and rng.random() < 0.5:
                for t in range(5):
                    A, X = gen.step("S1_nominal", t)
                    enc(A, X)
            losses = []
            for t in range(seq_len):
                A, X = gen.step(regime, t)
                losses.append(F.cross_entropy(clf(enc(A, X)).unsqueeze(0), target))
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
    torch.save(enc.state_dict(), path)
    return path


def _gnn(path, M):
    import torch
    from tritrack.legacy_v1_baselines import FairSTGNNEncoder

    if _GNN["path"] != path:
        torch.set_num_threads(1)
        enc = FairSTGNNEncoder(feat_dim=4, hidden=32, latent=16, layers=2, M0=M)
        enc.load_state_dict(torch.load(path))
        enc.eval()
        _GNN.update(enc=enc, path=path)
    return _GNN["enc"]


# -------------------------------------------------------------------------
# per-step quantities
# -------------------------------------------------------------------------

def sword_moments(A, rng, K=10, n_probes=16):
    """Exact copy of baselines_clean.SWORDDetector._chebyshev_moments."""
    n = A.shape[0]
    if n < 2:
        return np.zeros(K)
    d = A.sum(axis=1)
    d_inv_sqrt = np.where(d > 1e-8, 1.0 / np.sqrt(np.maximum(d, 1e-8)), 0.0)
    L_scaled = -(d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :])  # L_norm - I
    Z = rng.choice([-1.0, 1.0], size=(n, n_probes))
    m = np.zeros(K)
    T_prev = Z
    m[0] = np.sum(Z * T_prev) / (n * n_probes)
    T_curr = L_scaled @ T_prev
    m[1] = np.sum(Z * T_curr) / (n * n_probes)
    for k in range(2, K):
        T_next = 2.0 * (L_scaled @ T_curr) - T_prev
        m[k] = np.sum(Z * T_next) / (n * n_probes)
        T_prev, T_curr = T_curr, T_next
    return m


def lad_spectrum(A, k=10):
    out = np.zeros(k)
    if A.shape[0] == 0:
        return out
    L = np.diag(A.sum(axis=1)) - A
    ev = np.sort(np.abs(np.linalg.eigvalsh(L)))[::-1][:k]
    out[:len(ev)] = ev
    return out


def tel_summary(X):
    if X.shape[0] == 0:
        return np.zeros(16)
    return np.concatenate([X.mean(0), X.std(0), X.min(0), X.max(0)])


def extra_episode(job):
    topology, M, seed, r0, r1, ct, T, intensity, gnn_path, with_queue = job
    gen = GradedFogGraphGenerator(M, topology_mode=topology, seed=seed, intensity=None)
    if r0 != "S1_nominal":
        for tb in range(30):
            gen.step(r0, -30 + tb)
    rng = np.random.default_rng(seed)
    out = {k: np.zeros((T, 10 if k in ("sword", "lad") else 16), np.float32)
           for k in ("sword", "lad", "tel", "gnn")}
    if with_queue:
        out["queue"] = np.zeros((T, 3, 2), np.float32)
        sims = [FogTaskQueueSimulator(seed=seed) for _ in MODES]
    enc = None
    if gnn_path:
        import torch
        enc = _gnn(gnn_path, M)
        enc.reset()
    for t in range(T):
        if t == ct:
            gen.intensity = None if intensity is None else float(intensity)
        reg = r0 if t < ct else r1
        A, X = gen.step(reg, t)
        out["sword"][t] = sword_moments(A, rng)
        out["lad"][t] = lad_spectrum(A)
        out["tel"][t] = tel_summary(X)
        if enc is not None:
            with torch.no_grad():
                out["gnn"][t] = enc(A, X).numpy()
        if with_queue:
            for i, md in enumerate(MODES):
                out["queue"][t, i] = sims[i].step_metrics(A, X, reg, md)
    return out


def extra_dataset(r0, r1, ct, T, n_eps, seed_base, gnn_path, topology="paper", M=32,
                  intensity=None, with_queue=False, procs=4, cache_dir=None):
    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        key = f"extra_{topology}_M{M}_{r0}_{r1}_ct{ct}_T{T}_N{n_eps}_s{seed_base}_i{intensity}_q{int(with_queue)}"
        path = os.path.join(cache_dir, key.replace(">", "") + ".npz")
        if os.path.exists(path):
            z = np.load(path)
            return {k: z[k] for k in z.files}
    jobs = [(topology, M, seed_base + e, r0, r1, ct, T, intensity, gnn_path, with_queue)
            for e in range(n_eps)]
    if procs > 1:
        with Pool(procs) as pool:
            eps = pool.map(extra_episode, jobs, chunksize=max(1, n_eps // (8 * procs)))
    else:
        eps = [extra_episode(j) for j in jobs]
    data = {k: np.stack([e[k] for e in eps]) for k in eps[0]}
    if path:
        np.savez_compressed(path, **data)
    return data


# -------------------------------------------------------------------------
# detectors
# -------------------------------------------------------------------------

def threshold_runner(score, hs, refractory=10, warmup=20, first_valid=0, reset_wait=0):
    """Alarm when score >= h (score: (N, T)), with refractory period.
    reset_wait > 0: after an alarm the score is unavailable for reset_wait
    steps (SWORD buffer reset)."""
    hs = np.asarray(hs, np.float64)
    N, T = score.shape
    H = len(hs)
    al = np.zeros((H, N, T), bool)
    last = np.full((H, N), -10**9)
    avail = np.full((H, N), first_valid)
    for t in range(max(warmup, first_valid), T):
        s = score[:, t][None, :]
        fire = (s >= hs[:, None]) & (t - last > refractory) & (t >= avail)
        al[:, :, t] = fire
        last = np.where(fire, t, last)
        if reset_wait:
            avail = np.where(fire, t + reset_wait, avail)
    return al


SWORD_W, SWORD_WARMUP = 15, 30


def sword_score(mom, w=SWORD_W):
    N, T, _ = mom.shape
    c = np.concatenate([np.zeros((N, 1, mom.shape[2])), np.cumsum(mom, axis=1, dtype=np.float64)], axis=1)
    sc = np.full((N, T), -np.inf)
    t = np.arange(2 * w - 1, T)
    cur = (c[:, t + 1] - c[:, t + 1 - w]) / w
    ref = (c[:, t + 1 - w] - c[:, t + 1 - 2 * w]) / w
    sc[:, t] = np.abs(cur - ref).sum(axis=2)
    return sc


def sword_runner(score):
    return lambda _X, hs: threshold_runner(score, hs, warmup=SWORD_WARMUP,
                                           first_valid=2 * SWORD_W - 1, reset_wait=SWORD_W)


def lad_score(spec, windows=(5, 10)):
    s = spec.astype(np.float64)
    s = s / np.maximum(np.linalg.norm(s, axis=2, keepdims=True), 1e-12)
    N, T, d = s.shape
    out = np.full((N, T), -np.inf)
    for t in range(max(windows), T):
        best = np.zeros(N)
        for w in windows:
            C = s[:, t - w:t, :]                       # (N, w, d)
            _, _, vt = np.linalg.svd(C, full_matrices=False)
            u = vt[:, 0, :]                            # principal direction in R^d
            best = np.maximum(best, 1.0 - np.abs(np.einsum("nd,nd->n", u, s[:, t])))
        out[:, t] = best
    return out


class PCATelemetry:
    def __init__(self, tel_cal, var=0.90, lam=0.1):
        X = tel_cal.reshape(-1, tel_cal.shape[-1]).astype(np.float64)
        self.mu, self.sd = X.mean(0), np.maximum(X.std(0), 1e-6)
        Z = (X - self.mu) / self.sd
        ev, V = np.linalg.eigh(np.cov(Z, rowvar=False))
        o = np.argsort(ev)[::-1]
        ev, V = ev[o], V[:, o]
        self.k = int(np.searchsorted(np.cumsum(ev) / ev.sum(), var) + 1)
        self.P, self.ev = V[:, :self.k], np.maximum(ev[:self.k], 1e-9)
        self.lam = lam
        self.spe_mean = 1.0
        self.spe_mean = float(self._raw(tel_cal)[1].mean())

    def _raw(self, tel):
        Z = (tel.astype(np.float64) - self.mu) / self.sd
        sc = Z @ self.P
        t2 = (sc ** 2 / self.ev).sum(-1)
        spe = ((Z - sc @ self.P.T) ** 2).sum(-1)
        return t2, spe

    def score(self, tel):
        t2, spe = self._raw(tel)
        r = t2 / self.k + spe / max(self.spe_mean, 1e-9)
        out = np.empty_like(r)
        e = r[:, 0].copy()
        for t in range(r.shape[1]):
            e = self.lam * r[:, t] + (1 - self.lam) * e
            out[:, t] = e
        return out


def score_runner(score, warmup=20):
    return lambda _X, hs: threshold_runner(score, hs, warmup=warmup)
