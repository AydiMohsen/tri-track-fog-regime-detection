"""
experiments/intel_manifest.py
=================
Writes the reproducibility manifest of experiments/intel_trace.py: chronological split, link reconstruction rule, seeds,
and the list of real events with the rule that defines each of them.

Outputs (in --output):
  intel_manifest.json   splits, windows, seeds, link and telemetry rules
  intel_real_events.csv mote, step, time (UTC, 2004), event type, rule

Usage
  python -m experiments.intel_manifest --data-dir intel_raw --output results/intel_trace
"""

import argparse
import csv
import datetime as dt
import json
import os

import numpy as np

from experiments.intel_trace import BUCKET, DAY, M0, TIMEOUT, bucketize, clean, load_intel, real_event_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="intel_raw")
    ap.add_argument("--output", default="results/intel_trace")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--block", type=int, default=200)
    args = ap.parse_args()
    R, S = load_intel(args.data_dir)
    present, _ = bucketize(R)
    T = present.shape[0]
    deaths, onsets = real_event_steps(R)
    events = deaths + onsets
    t0 = dt.datetime(2004, 2, 28)
    B, W, CTF = args.block, 300, 200

    def blocks(d_lo, d_hi, step):
        out = []
        for t in range(int(d_lo * DAY), int(d_hi * DAY) - (B if step == B else W) + 1, step):
            span = B if step == B else W
            out.append({"start_step": t, "end_step": t + span, "kept": bool(clean(t, t + span, events))})
        return out

    cal = blocks(0.5, 6.5, B)
    val = blocks(6.5, 9.5, B)
    inj = blocks(6.5, 9.5, 100)
    iu = np.triu_indices(M0, 1)
    man = {
        "time_origin": "2004-02-28 00:00:00 (dataset local time as written in data.txt)",
        "step_seconds": BUCKET,
        "presence_rule": f"mote present at step t if it reported in bucket t or in one of the previous {TIMEOUT - 1} bucket(s)",
        "telemetry_rule": ("median of the bucket's readings, last value carried while present; "
                           "cpu <- (temperature-15)/25, mem <- humidity/100, battery <- (voltage-2.0)/0.8, "
                           "clipped to [0,1]; fixed physical ranges, no statistic estimated from the data"),
        "link_rule": ("connectivity.txt gives directional delivery probabilities p(s->r) averaged over the whole "
                      "deployment; undirected probability = (p(s->r)+p(r->s))/2 when both exist, the existing one "
                      "when only one exists, 0 otherwise; self-links ignored. At each step, a link between two "
                      "present motes is drawn independently with that probability (one draw per seed and step)."),
        "prospective_limitation": ("the aggregate connectivity file covers the whole deployment, so link "
                                   "probabilities use information that a prospective monitor would not have"),
        "link_probability_summary": {"mean": float(S[iu].mean()), "share_zero": float((S[iu] == 0).mean())},
        "splits": {
            "calibration": {"days": [0.5, 6.5], "block_steps": B, "overlap": False,
                            "link_seeds": list(range(args.seeds)), "blocks": cal},
            "validation_arl0": {"days": [6.5, 9.5], "block_steps": B, "overlap": False,
                                "link_seeds": list(range(100, 100 + args.seeds)), "blocks": val},
            "injected_faults": {"days": [6.5, 9.5], "window_steps": W, "stride_steps": 100,
                                "fault_step_in_window": CTF,
                                "overlap": "windows overlap by 200 steps; pre-fault parts are shared",
                                "link_seeds": list(range(200, 200 + args.seeds)), "windows": inj},
            "real_events": {"days": [0, float(T / DAY)], "link_seed": 424242,
                            "note": ("retrospective: one continuous run over the whole deployment with the "
                                     "detectors calibrated on days 0.5-6.5, so it overlaps the calibration "
                                     "and validation periods")},
        },
        "block_exclusion_rule": "a block/window is left out if a real event lies in [start-20, end)",
        "real_event_rules": {
            "mote_loss": f"last report of the mote + {TIMEOUT} buckets (observed end of reporting, not a verified hardware failure)",
            "sensor_failure_onset": "first reading with temperature > 60 C or humidity < 0 % or > 100 %",
        },
        "n_real_events": {"mote_loss": len(deaths), "sensor_failure_onset": len(onsets)},
        "evaluated_events_rule": ("an event is evaluated only if at least 10 motes are present during the whole "
                                  "hour before and the whole hour after it, and it is not in the last hour of the "
                                  "trace (run_intel_experiment.main, function ok)"),
    }
    os.makedirs(args.output, exist_ok=True)
    json.dump(man, open(os.path.join(args.output, "intel_manifest.json"), "w"), indent=1)
    last = {m: R[R[:, 1] == m, 0].max() for m in range(1, M0 + 1)}
    bad = (R[:, 2] > 60) | (R[:, 3] < 0) | (R[:, 3] > 100)
    with open(os.path.join(args.output, "intel_real_events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mote", "step", "time", "event", "rule"])
        rows = []
        for m, v in last.items():
            st = int(v // BUCKET) + TIMEOUT
            rows.append((m, st, (t0 + dt.timedelta(seconds=float(v))).isoformat(), "mote_loss",
                         "last report + timeout"))
        for m in range(1, M0 + 1):
            sel = (R[:, 1] == m) & bad
            if sel.any():
                v = R[sel, 0].min()
                rows.append((m, int(v // BUCKET), (t0 + dt.timedelta(seconds=float(v))).isoformat(),
                             "sensor_failure_onset", "temperature > 60 C or humidity outside 0-100 %"))
        for r in sorted(rows, key=lambda x: x[1]):
            w.writerow(r)
    print(json.dumps(man["n_real_events"]), len(cal), len(val), len(inj))


if __name__ == "__main__":
    main()
