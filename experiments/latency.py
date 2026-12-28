"""
experiments/latency.py
========================
End-to-end per-step cost of the final hybrid detector.

For M0 in {32, 64, 128, 256, 512} (paper topology generator, S1 regime),
one process, one thread for numpy/BLAS. Each step times, separately and in
total: graph snapshot (generator output), Track 1 statistics, Track 2
persistent homology, Track 3 normalised-Laplacian spectrum, the detector
update (three EWMA-CUSUMs + MEWMA on the 22-dim vector, as in
docs/state_machine.md) and the attribution update. Generation of the graph
by the simulator itself is excluded. Reports median, p95, p99 and max
latency in ms, peak Python memory (tracemalloc) and resident memory, plus
hardware and library versions.

Usage
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m experiments.latency --output results/latency
"""

import argparse
import json
import os
import platform
import resource
import subprocess
import time
import tracemalloc

import numpy as np

from tritrack.baselines import CausalFaultAttributor
from tritrack.simulator import compute_graph_stats, compute_ph_signature, compute_spectral_signature
from tritrack.calibration import GradedFogGraphGenerator


def bench(M, steps, warm=20, seed=0):
    gen = GradedFogGraphGenerator(M, topology_mode="paper", seed=seed)
    rng = np.random.default_rng(seed)
    d = 22
    Sinv = np.eye(d, dtype=np.float32)
    scale = np.ones(d, np.float32)
    mu = {k: None for k in ("T1", "T2", "T3")}
    S = {k: 0.0 for k in mu}
    m22, Z = None, np.zeros(d, np.float32)
    att = CausalFaultAttributor(confirm_window=10)
    parts = {k: [] for k in ("stats", "ph", "spec", "detector", "attribution", "total", "ph_h0_only")}
    tracemalloc.start()
    for t in range(steps + warm):
        A, X = gen.step("S1_nominal", t)
        t0 = time.perf_counter()
        s = compute_graph_stats(A, X, M0=M)
        t1 = time.perf_counter()
        p = compute_ph_signature(A, X, max_dim=1)["features"]
        t2 = time.perf_counter()
        sp = compute_spectral_signature(A, k=10, normalized=True)
        t3 = time.perf_counter()
        t_spec = t3 - t2
        compute_ph_signature(A, X, max_dim=0)
        th0 = time.perf_counter() - t3
        t3 = time.perf_counter()
        x = {"T1": np.asarray(s, np.float32), "T2": np.asarray(p, np.float32), "T3": np.asarray(sp, np.float32)}
        x22 = np.concatenate([x["T1"], x["T2"], x["T3"]])
        fired = False
        for k in ("T1", "T2", "T3"):
            if mu[k] is None:
                mu[k] = x[k].copy()
            S[k] = max(0.0, S[k] + float(np.linalg.norm(x[k] - mu[k])) - 0.1)
            mu[k] = 0.95 * mu[k] + 0.05 * x[k]
            if S[k] > 1e9:
                S[k], mu[k], fired = 0.0, x[k].copy(), True
        if m22 is None:
            m22 = x22.copy()
        Z = 0.002 * ((x22 - m22) / scale) + 0.998 * Z
        Q = float(Z @ Sinv @ Z)
        m22 = 0.95 * m22 + 0.05 * x22
        if Q > 1e9:
            fired = True
        t4 = time.perf_counter()
        att.step(x["T1"], x["T3"], t, alarm_fired=fired or (rng.random() < 0.001))
        t5 = time.perf_counter()
        if t >= warm:
            for k, v in (("stats", t1 - t0), ("ph", t2 - t1), ("spec", t_spec), ("detector", t4 - t3),
                         ("attribution", t5 - t4), ("total", t5 - t0 - th0), ("ph_h0_only", th0)):
                parts[k].append(v * 1000)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    q = lambda v, p: float(np.percentile(v, p))
    return {"M0": M, "steps": steps, "mean_edges": None,
            "ms": {k: {"median": q(v, 50), "p95": q(v, 95), "p99": q(v, 99), "max": float(np.max(v))}
                   for k, v in parts.items()},
            "peak_python_mb": peak / 2**20,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results/latency")
    ap.add_argument("--sizes", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    import gudhi, scipy, torch  # noqa: F401  (versions only)
    cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    model = next((l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("Model name")), "unknown")
    out = {"hardware": {"cpu": model, "logical_cpus": os.cpu_count(), "python": platform.python_version(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "gudhi": gudhi.__version__,
                        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                                   "MKL_NUM_THREADS")}},
           "note": ("detector thresholds are set unreachably high so that every step runs the full update; "
                    "the attribution is triggered at random (0.1 % of steps) to include its confirmation "
                    "window cost; graph generation by the simulator is excluded"),
           "results": []}
    for M in args.sizes:
        steps = 500 if M <= 128 else (200 if M <= 256 else 100)
        r = bench(M, steps)
        out["results"].append(r)
        print(M, {k: round(v["median"], 2) for k, v in r["ms"].items()}, round(r["peak_python_mb"], 1), flush=True)
        json.dump(out, open(os.path.join(args.output, "results.json"), "w"), indent=1)
    L = ["# End-to-end per-step latency of the hybrid detector\n",
         f"CPU: {out['hardware']['cpu']}, {out['hardware']['logical_cpus']} logical CPUs, one thread; "
         f"Python {out['hardware']['python']}, numpy {out['hardware']['numpy']}, scipy {out['hardware']['scipy']}, "
         f"gudhi {out['hardware']['gudhi']}.\n", out["note"] + ".\n",
         "| M0 | steps | T1 median | T2 (PH H0+H1) median | T2 (H0 only) median | T3 median | detector median | attribution median | total median | total p95 | total p99 | total max | peak Python MB |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["results"]:
        ms = r["ms"]
        L.append(f"| {r['M0']} | {r['steps']} | {ms['stats']['median']:.3f} | {ms['ph']['median']:.2f} | {ms['ph_h0_only']['median']:.2f} | {ms['spec']['median']:.2f} "
                 f"| {ms['detector']['median']:.3f} | {ms['attribution']['median']:.3f} | {ms['total']['median']:.2f} "
                 f"| {ms['total']['p95']:.2f} | {ms['total']['p99']:.2f} | {ms['total']['max']:.2f} | {r['peak_python_mb']:.1f} |")
    open(os.path.join(args.output, "summary.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
