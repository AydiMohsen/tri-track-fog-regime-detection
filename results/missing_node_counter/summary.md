# Simple operational comparator: missing-node counter

missing nodes vs max of last 30 steps.

## Intel Berkeley Lab


### ARL0 target 200: realised ARL0 on validation blocks, then mean censored delay (miss %) on injected faults

| Detector | realised ARL0 | node_crash | link_degradation | partition | telemetry_drift |
|---|---|---|---|---|---|
| Tri-track OR | 324 | 5.8 (1) | 0.9 (0) | 0.3 (0) | 12.4 (0) |
| Hybrid | 270 | 5.5 (0) | 0.6 (0) | 0.1 (0) | 6.7 (0) |
| Missing-node counter | no alarm, > 2196 | 0.0 (0) | 100.0 (100) | 100.0 (100) | 100.0 (100) |

Real events, target 200 (34 mote losses, 51 sensor-failure onsets): hit within 1 h vs local chance; alarms per day on days 0.5-9.5; first day above nominal mean + 3 SD

| Detector | mote loss | sensor failure | alarms/day nominal | first flagged day |
|---|---|---|---|---|
| Tri-track OR | 82 % vs 81 % | 45 % vs 44 % | 2.2 | 12 |
| Hybrid | 85 % vs 82 % | 61 % vs 62 % | 2.5 | 17 |
| Missing-node counter | 82 % vs 68 % | 49 % vs 52 % | 1.6 | 12 |

### ARL0 target 1000: realised ARL0 on validation blocks, then mean censored delay (miss %) on injected faults

| Detector | realised ARL0 | node_crash | link_degradation | partition | telemetry_drift |
|---|---|---|---|---|---|
| Tri-track OR | 2025 | 78.9 (75) | 0.6 (0) | 0.1 (0) | 31.5 (0) |
| Hybrid | 2025 | 8.5 (0) | 0.7 (0) | 0.1 (0) | 8.0 (0) |
| Missing-node counter | no alarm, > 2196 | 0.0 (0) | 100.0 (100) | 100.0 (100) | 100.0 (100) |

Real events, target 1000 (34 mote losses, 51 sensor-failure onsets): hit within 1 h vs local chance; alarms per day on days 0.5-9.5; first day above nominal mean + 3 SD

| Detector | mote loss | sensor failure | alarms/day nominal | first flagged day |
|---|---|---|---|---|
| Tri-track OR | 79 % vs 76 % | 33 % vs 31 % | 0.2 | 11 |
| Hybrid | 79 % vs 80 % | 45 % vs 50 % | 0.5 | 11 |
| Missing-node counter | 76 % vs 59 % | 45 % vs 45 % | 0.5 | 11 |

## FlockLab sky


### ARL0 target 50: realised ARL0, alarms/day, then mean censored delay (miss %)

| Detector | realised ARL0 | alarms/day | node_crash | link_degradation | partition | prr_attenuation | node_radio_degradation | node_crash_1node | link_degradation_10pct | prr_attenuation_0.85 | node_radio_degradation_1node |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tri-track OR | 62 | 0.06 | 1.0 (0) | 0.5 (0) | 0.5 (0) | 1.0 (2) | 1.0 (0) | 22.3 (63) | 1.9 (0) | 2.1 (5) | 15.5 (34) |
| Hybrid | 66 | 0.02 | 2.5 (0) | 1.1 (0) | 1.1 (0) | 1.7 (0) | 2.5 (0) | 18.5 (25) | 4.8 (0) | 2.1 (0) | 13.5 (14) |
| Missing-node counter | 89 | 0.05 | 0.0 (0) | 24.1 (73) | 24.1 (73) | 24.1 (73) | 24.1 (73) | 0.5 (2) | 24.1 (73) | 24.1 (73) | 24.1 (73) |

### ARL0 target 100: realised ARL0, alarms/day, then mean censored delay (miss %)

| Detector | realised ARL0 | alarms/day | node_crash | link_degradation | partition | prr_attenuation | node_radio_degradation | node_crash_1node | link_degradation_10pct | prr_attenuation_0.85 | node_radio_degradation_1node |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tri-track OR | 77 | 0.04 | 1.1 (0) | 0.4 (0) | 0.4 (0) | 0.7 (1) | 1.2 (0) | 23.9 (70) | 2.4 (0) | 1.1 (2) | 18.3 (43) |
| Hybrid | 122 | 0.01 | 2.3 (0) | 0.3 (0) | 0.1 (0) | 1.0 (0) | 2.6 (0) | 23.2 (55) | 5.7 (1) | 1.1 (0) | 19.0 (36) |
| Missing-node counter | no alarm, > 1323 | 0.00 | 0.0 (0) | 30.0 (100) | 30.0 (100) | 30.0 (100) | 30.0 (100) | 27.3 (91) | 30.0 (100) | 30.0 (100) | 30.0 (100) |

## FlockLab dpp


### ARL0 target 50: realised ARL0, alarms/day, then mean censored delay (miss %)

| Detector | realised ARL0 | alarms/day | node_crash | link_degradation | partition | prr_attenuation | node_radio_degradation | node_crash_1node | link_degradation_10pct | prr_attenuation_0.85 | node_radio_degradation_1node |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tri-track OR | 73 | 0.05 | 2.0 (0) | 0.7 (0) | 0.6 (0) | 2.0 (3) | 1.9 (1) | 24.7 (73) | 8.1 (12) | 2.0 (3) | 24.5 (74) |
| Hybrid | 45 | 0.05 | 4.5 (0) | 2.3 (0) | 2.1 (0) | 2.6 (0) | 3.6 (0) | 16.3 (21) | 10.4 (1) | 3.2 (0) | 15.0 (12) |
| Missing-node counter | 37 | 0.11 | 0.0 (0) | 16.2 (35) | 16.2 (35) | 16.2 (35) | 16.2 (35) | 0.0 (0) | 16.2 (35) | 16.2 (35) | 16.2 (35) |

### ARL0 target 100: realised ARL0, alarms/day, then mean censored delay (miss %)

| Detector | realised ARL0 | alarms/day | node_crash | link_degradation | partition | prr_attenuation | node_radio_degradation | node_crash_1node | link_degradation_10pct | prr_attenuation_0.85 | node_radio_degradation_1node |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tri-track OR | 179 | 0.01 | 3.4 (1) | 1.3 (0) | 1.0 (0) | 1.9 (0) | 3.0 (0) | 27.8 (89) | 21.8 (59) | 2.3 (0) | 28.2 (91) |
| Hybrid | 60 | 0.03 | 5.1 (0) | 2.9 (0) | 2.1 (0) | 2.8 (0) | 4.7 (0) | 19.4 (33) | 13.3 (2) | 3.5 (0) | 18.7 (27) |
| Missing-node counter | 187 | 0.02 | 0.0 (0) | 27.3 (88) | 27.3 (88) | 27.3 (88) | 27.3 (88) | 22.3 (69) | 27.3 (88) | 27.3 (88) | 27.3 (88) |
