"""Checks that the vectorised revision code reproduces the original v2 code.

Run from the repository root:  python tests/test_revision_equivalence.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tritrack.simulator import FogGraphGenerator  # noqa: E402
from tritrack.baselines import (  # noqa: E402
    CUSUMDetector, MultiTrackFusion, calibrate_cusum_kappa,
)
from tritrack.calibration import (  # noqa: E402
    GradedFogGraphGenerator, batch_cusum, fuse_or, kappa_and_dev_stats,
    simulate_dataset,
)


def test_generator_identity():
    for regime in ("S1_nominal", "S2_churn", "S3_link_degradation", "S5_reconfig",
                   "S7_isodensity_rewiring", "S8_telemetry_drift"):
        g0 = FogGraphGenerator(32, seed=11)
        g1 = GradedFogGraphGenerator(32, seed=11, intensity=None)
        for t in range(40):
            A0, X0 = g0.step(regime, t)
            A1, X1 = g1.step(regime, t)
            assert np.array_equal(A0, A1) and np.array_equal(X0, X1), regime


def test_kappa():
    d = simulate_dataset("S1_nominal", "S1_nominal", 0, 150, 6, seed_base=123, procs=1)
    for key in ("stats", "ph", "spec"):
        k_ref = calibrate_cusum_kappa(list(d[key]), alpha=0.05, warmup=10)
        k_vec, _, _ = kappa_and_dev_stats(d[key], alpha=0.05, warmup=10)
        assert abs(k_ref - k_vec) <= 1e-5 * max(1.0, abs(k_ref)), (key, k_ref, k_vec)


def test_cusum_and_fusion():
    d = simulate_dataset("S2_churn", "S3_link_degradation", 60, 160, 8, seed_base=321, procs=1)
    kap = {k: kappa_and_dev_stats(d[k])[0] for k in ("stats", "ph", "spec")}
    ths = {"stats": [0.05, 0.2, 0.6], "ph": [0.5, 2.0, 6.0], "spec": [0.1, 0.4, 1.2]}
    n_diff, n_tot = 0, 0
    for key in ("stats", "ph", "spec"):
        al = batch_cusum(d[key], kap[key], ths[key])
        for hi, h in enumerate(ths[key]):
            for e in range(d[key].shape[0]):
                det = CUSUMDetector(kappa=kap[key], threshold=h, alpha=0.05, warmup=20)
                for t in range(d[key].shape[1]):
                    det.step(d[key][e, t], t)
                ref = np.zeros(d[key].shape[1], bool)
                ref[det.alarms] = True
                n_diff += int((ref != al[hi, e]).sum())
                n_tot += len(det.alarms)
    assert n_diff == 0, f"{n_diff} alarm mismatches out of {n_tot}"

    h = {"stats": 0.2, "ph": 2.0, "spec": 0.4}
    per = [batch_cusum(d[k], kap[k], [h[k]])[0] for k in ("stats", "ph", "spec")]
    fused = fuse_or(per)
    for e in range(d["stats"].shape[0]):
        f = MultiTrackFusion({
            "Track1": CUSUMDetector(kap["stats"], h["stats"], warmup=20),
            "Track2": CUSUMDetector(kap["ph"], h["ph"], warmup=20),
            "Track3": CUSUMDetector(kap["spec"], h["spec"], warmup=20),
        })
        for t in range(d["stats"].shape[1]):
            f.step(d["stats"][e, t], d["ph"][e, t], d["spec"][e, t], t)
        assert list(np.flatnonzero(fused[e])) == f.alarms, e


if __name__ == "__main__":
    test_generator_identity()
    print("generator identity: OK")
    test_kappa()
    print("kappa calibration: OK")
    test_cusum_and_fusion()
    print("batch CUSUM + OR fusion vs original classes: OK")
