# Intel Berkeley Lab trace — summary (generated)

25706 steps of 120 s; node presence and telemetry are real; links are drawn at each step from the real per-pair delivery probabilities (expected density 0.125); 5 link draws; calibration days 0.5-6.5, validation and injected faults days 6.5-9.5, leaving out blocks and windows that contain a real fault event (90 calibration and 45 validation blocks). Hybrid: lambda = 0.002, beta = 0.2.

Mean present motes per day: 49, 52, 52, 51, 51, 51, 51, 52, 52, 52, 52, 20, 29, 49, 49, 48, 32, 23, 47, 39, 46, 47, 45, 38, 45, 40, 34, 31, 34, 37, 29, 25, 21, 19, 0, 0

## A. Injected faults on quiet real windows (fault at step 200, censored at 100)

### ARL0 target 200

| method | measured ARL0 [Garwood 95%] | node_crash | link_degradation | partition | telemetry_drift |
|---|---|---|---|---|---|
| CUSUM-T1 | 2700 [924, 13093] | 0.00 (0%) | 52.55 (49%) | 1.20 (0%) | 4.65 (0%) |
| OR(T1,T3) @a/2 | 675 [386, 1306] | 1.01 (0%) | 0.24 (0%) | 0.07 (0%) | 7.97 (0%) |
| Tri-track @a/3 | 324 [219, 501] | 5.75 (1%) | 0.90 (0%) | 0.35 (0%) | 12.45 (0%) |
| Concat-z(T1+T3) | 540 [327, 965] | 0.49 (0%) | 0.11 (0%) | 0.07 (0%) | 52.99 (31%) |
| MEWMA | 213 [155, 301] | 5.33 (0%) | 9.49 (0%) | 5.11 (0%) | 6.24 (0%) |
| Hybrid | 270 [189, 400] | 5.55 (0%) | 0.57 (0%) | 0.05 (0%) | 6.66 (0%) |

### ARL0 target 1000

| method | measured ARL0 [Garwood 95%] | node_crash | link_degradation | partition | telemetry_drift |
|---|---|---|---|---|---|
| CUSUM-T1 | no alarm in 8100 steps, > 2196 | 94.99 (94%) | 100.00 (100%) | 100.00 (100%) | 21.69 (0%) |
| OR(T1,T3) @a/2 | 8100 [1454, 319933] | 84.91 (78%) | 0.53 (0%) | 0.04 (0%) | 31.39 (0%) |
| Tri-track @a/3 | 2025 [791, 7432] | 78.90 (75%) | 0.57 (0%) | 0.05 (0%) | 31.52 (0%) |
| Concat-z(T1+T3) | 2700 [924, 13093] | 0.90 (0%) | 0.25 (0%) | 0.03 (0%) | 79.25 (69%) |
| MEWMA | 2700 [924, 13093] | 8.32 (0%) | 15.03 (0%) | 7.60 (0%) | 8.00 (0%) |
| Hybrid | 2025 [791, 7432] | 8.51 (0%) | 0.69 (0%) | 0.07 (0%) | 8.04 (0%) |

## B. Real events, one continuous run (34 permanent mote losses, 51 sensor-failure onsets, window 30 steps = 1 h)

### ARL0 target 200

| method | alarms/step nominal | alarms/step degraded | mote loss hit (1 h) | chance | sensor failure hit (1 h) | chance |
|---|---|---|---|---|---|---|
| CUSUM-T1 | 0.0046 | 0.0389 | 68% | 60% | 53% | 49% |
| OR(T1,T3) @a/2 | 0.0026 | 0.0492 | 85% | 82% | 47% | 50% |
| Tri-track @a/3 | 0.0029 | 0.0471 | 82% | 81% | 45% | 44% |
| Concat-z(T1+T3) | 0.0019 | 0.0543 | 85% | 83% | 53% | 54% |
| MEWMA | 0.0026 | 0.0294 | 85% | 81% | 55% | 56% |
| Hybrid | 0.0034 | 0.0452 | 85% | 82% | 61% | 62% |

### ARL0 target 1000

| method | alarms/step nominal | alarms/step degraded | mote loss hit (1 h) | chance | sensor failure hit (1 h) | chance |
|---|---|---|---|---|---|---|
| CUSUM-T1 | 0.0006 | 0.0010 | 6% | 3% | 4% | 1% |
| OR(T1,T3) @a/2 | 0.0003 | 0.0391 | 76% | 77% | 35% | 31% |
| Tri-track @a/3 | 0.0003 | 0.0387 | 79% | 76% | 33% | 31% |
| Concat-z(T1+T3) | 0.0003 | 0.0468 | 85% | 80% | 41% | 44% |
| MEWMA | 0.0009 | 0.0188 | 79% | 69% | 41% | 38% |
| Hybrid | 0.0006 | 0.0414 | 79% | 80% | 45% | 50% |

Chance = share of all eligible steps within one day of each event that are followed by an alarm within one hour (same detector, same run): the hit rate expected without any link to the event.