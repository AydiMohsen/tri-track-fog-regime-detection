"""
tritrack/mewma.py
===============
Joint fusion of the three tracks (option 1) with per-track diagnosis
(option 4), as a variant of the OR fusion of three EWMA-CUSUMs at alpha/3.

Detection (option 1)
  The 22-dim vector x_t = [T1 (6) | T2 (6) | T3 (10)] is compared with the
  same adaptive EWMA reference as the existing detectors
  (m_t = 0.95 m_{t-1} + 0.05 x_t, reset to x_t after an alarm). The
  residual r_t = (x_t - m_{t-1}) / s, with one scale per track (its H0 RMS
  residual), feeds a multivariate EWMA

      Z_t  = lam * r_t + (1 - lam) * Z_{t-1}
      Q_t  = Z_t' S^{-1} Z_t        (alarm when Q_t >= h, then Z = 0)

  S is the empirical covariance of Z on H0 streams with a ridge
  rho * tr(S)/d * I. Weak evidence spread over several tracks therefore
  accumulates in a single statistic, and a single threshold h is calibrated
  to the target ARL0 exactly like the other detectors (no Bonferroni split).

Diagnosis (option 4)
  At an alarm, Z is split into five feature groups: node (T1 active-node
  ratio), link (T1 density and mean degree), telemetry (T1 cpu/mem/battery),
  ph (T2) and spec (T3). Each group statistic Z_g' S_gg^{-1} Z_g is divided by
  its H0 99th percentile (floored at the chi-square 99% quantile); the largest one names the diagnosing track and,
  through a rule fixed before any test run, the fault class.
"""

import numpy as np
from scipy.stats import chi2

TRACK_SLICES = {"T1": slice(0, 6), "T2": slice(6, 12), "T3": slice(12, 22)}
GROUPS = {
    "node": [0],
    "link": [1, 2],
    "telemetry": [3, 4, 5],
    "ph": list(range(6, 12)),
    "spec": list(range(12, 22)),
}
TRACK_OF_GROUP = {"node": "T1", "link": "T1", "telemetry": "T1", "ph": "T2", "spec": "T3"}


def stack_tracks(data):
    return np.concatenate([data["stats"], data["ph"], data["spec"]], axis=2).astype(np.float32)


def _residuals(X, alpha, warmup, scale=None, lam=None):
    """Free-running pass (no alarms). Returns residuals (or MEWMA Z if lam)
    for t >= warmup, stacked over episodes."""
    N, T, d = X.shape
    a, b = np.float32(alpha), np.float32(1.0 - alpha)
    m = X[:, 0].copy()
    Z = np.zeros((N, d), np.float32)
    out = []
    sc = np.ones(d, np.float32) if scale is None else scale
    for t in range(1, T):
        r = (X[:, t] - m) / sc
        if lam is not None:
            Z = np.float32(lam) * r + np.float32(1.0 - lam) * Z
        if t >= warmup:
            out.append(Z.copy() if lam is not None else r)
        m = b * m + a * X[:, t]
    return np.concatenate(out, axis=0)


def fit_mewma(Xcal, lam, alpha=0.05, ridge=0.05, warmup=20, track_slices=None):
    """Fit scales, covariance and diagnostic quantiles on H0 streams.

    track_slices: one scale per slice (default: the three Tri-track tracks
    of the 22-dim vector). Diagnostic groups are only fitted for the
    default 22-dim layout."""
    r = _residuals(Xcal, alpha, warmup)
    scale = np.ones(Xcal.shape[2], np.float32)
    slices = TRACK_SLICES if track_slices is None else track_slices
    for sl in slices.values():
        scale[sl] = max(float(np.sqrt(np.mean(r[:, sl] ** 2))), 1e-6)
    Zs = _residuals(Xcal, alpha, warmup, scale=scale, lam=lam).astype(np.float64)
    S = np.cov(Zs, rowvar=False)
    d = S.shape[0]
    S_reg = S + ridge * np.trace(S) / d * np.eye(d)
    Sinv = np.linalg.inv(S_reg)
    g_inv, g_q = {}, {}
    groups = GROUPS if (track_slices is None and d == 22) else {}
    for g, idx in groups.items():
        gi = np.linalg.inv(S_reg[np.ix_(idx, idx)])
        q = np.einsum("ni,ij,nj->n", Zs[:, idx], gi, Zs[:, idx])
        # floor at the chi-square 99% quantile: a feature that never moves on
        # H0 (e.g. the active-node ratio on S1) would otherwise get a zero
        # quantile and dominate every diagnosis
        g_inv[g] = gi
        g_q[g] = max(float(np.quantile(q, 0.99)), float(chi2.ppf(0.99, len(idx))))
    return {"lam": float(lam), "alpha": float(alpha), "ridge": float(ridge),
            "scale": scale, "Sinv": Sinv.astype(np.float32),
            "group_inv": g_inv, "group_q99": g_q,
            "h0_mean_Q": float(np.mean(np.einsum("ni,ij,nj->n", Zs, Sinv, Zs)))}


def batch_mewma(X, model, thresholds, refractory=10, warmup=20, keep_z=False):
    """Run the MEWMA fusion for H thresholds at once.

    Returns alarms (H, N, T); with keep_z=True and H == 1 also the Z vector
    at every alarm as a dict {(episode, t): Z}."""
    X = np.asarray(X, np.float32)
    N, T, d = X.shape
    th = np.atleast_1d(np.asarray(thresholds, dtype=np.float64))
    H = len(th)
    lam = np.float32(model["lam"])
    a, b = np.float32(model["alpha"]), np.float32(1.0 - model["alpha"])
    sc, Sinv = model["scale"], model["Sinv"]
    m = np.repeat(X[None, :, 0, :], H, axis=0)
    Z = np.zeros((H, N, d), np.float32)
    last = np.full((H, N), -(10**9), dtype=np.int64)
    alarms = np.zeros((H, N, T), bool)
    zs = {}
    thc = th[:, None]
    for t in range(1, T):
        x = X[None, :, t, :]
        Z = lam * ((x - m) / sc) + (np.float32(1.0) - lam) * Z
        Q = np.einsum("hnd,de,hne->hn", Z, Sinv, Z)
        m = b * m + a * x
        if t >= warmup:
            al = (Q >= thc) & ((t - last) > refractory)
            if al.any():
                if keep_z and H == 1:
                    for e in np.flatnonzero(al[0]):
                        zs[(int(e), t)] = Z[0, e].copy()
                Z[al] = 0.0
                m[al] = np.broadcast_to(x, m.shape)[al]
                last[al] = t
                alarms[:, :, t] = al
    return (alarms, zs) if keep_z else alarms


def diagnose(z, model):
    """Per-group normalised contributions, dominant group/track and fault class.

    Fault-class rule (fixed before testing):
      node dominant       -> node_disruption
      link dominant       -> link_degradation if the density residual is
                             negative, topology_reconfig otherwise
      telemetry dominant  -> telemetry_drift
      ph or spec dominant -> topology_reconfig
    """
    z = np.asarray(z, np.float64)
    contrib = {g: float(z[idx] @ model["group_inv"][g] @ z[idx]) / model["group_q99"][g]
               for g, idx in GROUPS.items()}
    g = max(contrib, key=contrib.get)
    if g == "node":
        cls = "node_disruption"
    elif g == "link":
        cls = "link_degradation" if z[1] < 0 else "topology_reconfig"
    elif g == "telemetry":
        cls = "telemetry_drift"
    else:
        cls = "topology_reconfig"
    return {"group": g, "track": TRACK_OF_GROUP[g], "fault_class": cls, "contrib": contrib}
