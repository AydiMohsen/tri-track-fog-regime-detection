# Long-run false alarms, diagnosis, closed loop (paper topology, hybrid lambda 0.002, beta 0.2)

## 1. Which false-alarm quantity is estimated

Long trajectories of 30 000 steps (100 on S1, 60 on S2), thresholds of the paper. First passage = time from the end of warm-up to the first false alarm (exponential MLE with censoring, 95 % CI); long run = active steps / alarms (the paper's estimator).

| Regime | Target | Method | first passage mean [CI] | KM median | long run [Garwood] | long run trajectory bootstrap | mean gap | P(alarm in 1st day) | P(alarm per day, steady) | short streams (2 000) |
|---|---|---|---|---|---|---|---|---|---|---|
| S1_nominal | 1000 | CUSUM-T1 | 946 [778; 1163] | 559 | 950 [917; 984] | [870; 1042] | 912 | 80 % | 70 % | 983 |
| S1_nominal | 1000 | CUSUM-T3 | 3906 [3211; 4800] | 1200 | 902 [872; 933] | [703; 1224] | 718 | 54 % | 50 % | 1093 |
| S1_nominal | 1000 | Tri-track OR | 1137 [935; 1397] | 778 | 924 [893; 957] | [820; 1035] | 884 | 70 % | 68 % | 1038 |
| S1_nominal | 1000 | MEWMA | 14317 [11503; 18055] | 5207 | 1346 [1291; 1403] | [903; 2330] | 404 | 38 % | 14 % | 1038 |
| S1_nominal | 1000 | Hybrid | 4675 [3840; 5752] | 2712 | 1275 [1224; 1328] | [892; 2016] | 877 | 45 % | 27 % | 1086 |
| S1_nominal | 10000 | CUSUM-T1 | 10434 [8479; 12992] | 6120 | 8305 [7491; 9233] | [7224; 9703] | 4876 | 16 % | 15 % | 8839 |
| S1_nominal | 10000 | CUSUM-T3 | 49784 [36959; 68790] | - | 7495 [6795; 8287] | [4729; 15296] | 1350 | 5 % | 9 % | 11647 |
| S1_nominal | 10000 | Tri-track OR | 11738 [9582; 14543] | 8647 | 8715 [7841; 9715] | [6939; 11146] | 4217 | 11 % | 14 % | 11512 |
| S1_nominal | 10000 | MEWMA | 155765 [97287; 267392] | - | 11443 [10138; 12965] | [6532; 29698] | 702 | 4 % | 3 % | 11786 |
| S1_nominal | 10000 | Hybrid | 45245 [34125; 61364] | - | 9797 [8759; 10995] | [6007; 20395] | 1176 | 7 % | 6 % | 10312 |
| S2_churn | 1000 | CUSUM-T1 | 1820 [1414; 2385] | 1090 | 934 [893; 977] | [882; 992] | 849 | 55 % | 57 % | 975 |
| S2_churn | 1000 | CUSUM-T3 | 7217 [5504; 9664] | 1518 | 942 [900; 985] | [706; 1359] | 677 | 45 % | 40 % | 1193 |
| S2_churn | 1000 | Tri-track OR | 1835 [1426; 2405] | 1222 | 1106 [1053; 1161] | [946; 1304] | 1004 | 53 % | 49 % | 1094 |
| S2_churn | 1000 | MEWMA | 12940 [9639; 17809] | 58 | 6638 [5893; 7505] | [4928; 9519] | 889 | 63 % | 2 % | 931 |
| S2_churn | 1000 | Hybrid | 3509 [2721; 4610] | 64 | 3945 [3599; 4333] | [3206; 4942] | 2529 | 63 % | 16 % | 1014 |
| S2_churn | 10000 | CUSUM-T1 | 14352 [10944; 19216] | 9705 | 9131 [7941; 10553] | [7621; 11313] | 3570 | 8 % | 9 % | 12122 |
| S2_churn | 10000 | CUSUM-T3 | 45002 [30931; 68288] | - | 10902 [9360; 12777] | [6840; 21414] | 2239 | 10 % | 7 % | 14488 |
| S2_churn | 10000 | Tri-track OR | 17048 [12858; 23122] | 10369 | 9776 [8461; 11358] | [7589; 13130] | 3643 | 13 % | 9 % | 11880 |
| S2_churn | 10000 | MEWMA | 93041 [56411; 166236] | - | 74950 [50372; 116978] | [48616; 149900] | 1188 | 22 % | 0 % | 8366 |
| S2_churn | 10000 | Hybrid | 41510 [28721; 62469] | - | 35271 [26826; 47371] | [25697; 52906] | 5693 | 20 % | 2 % | 10068 |

## 2. Diagnosis with one scoring rule (pooled over the 8 transitions, 1 600 episodes)

Prediction = label set of the first post-change alarm; undetermined = empty set; missed = empty set in the all-episode metrics.


### ARL0 target 1000

| Method | detected | exact given detection | exact and detected | partial given detection | undetermined | macro-F1 given detection | macro-F1 all episodes | Hamming all |
|---|---|---|---|---|---|---|---|---|
| CUSUM-T1 | 75 % | 87 % | 66 % | 100 % | 0 % | 0.94 | 0.83 | 0.09 |
| CUSUM-T3 | 78 % | 83 % | 64 % | 96 % | 2 % | 0.74 | 0.63 | 0.09 |
| Tri-track OR | 88 % | 88 % | 77 % | 98 % | 0 % | 0.94 | 0.87 | 0.06 |
| MEWMA | 99 % | 76 % | 75 % | 86 % | 13 % | 0.87 | 0.86 | 0.06 |
| Hybrid | 98 % | 77 % | 76 % | 87 % | 12 % | 0.88 | 0.87 | 0.06 |
| SWORD | 80 % | 76 % | 61 % | 87 % | 6 % | 0.65 | 0.60 | 0.11 |
| LAD | 80 % | 75 % | 60 % | 87 % | 12 % | 0.71 | 0.59 | 0.10 |
| PCA-T2/SPE (telemetry) | 57 % | 55 % | 31 % | 85 % | 11 % | 0.55 | 0.52 | 0.18 |
| GNN encoder | 74 % | 84 % | 63 % | 99 % | 1 % | 0.92 | 0.81 | 0.09 |
| Hybrid (v2 + MEWMA fallback) | 98 % | 87 % | 86 % | 97 % | 0 % | 0.93 | 0.93 | 0.04 |
| Hybrid (rule of the paper) | 98 % | 74 % | 72 % | 87 % | 0 % | 0.81 | 0.80 | 0.10 |
| MEWMA (v2 + MEWMA fallback) | 99 % | 88 % | 87 % | 98 % | 0 % | 0.94 | 0.93 | 0.04 |

### ARL0 target 10000

| Method | detected | exact given detection | exact and detected | partial given detection | undetermined | macro-F1 given detection | macro-F1 all episodes | Hamming all |
|---|---|---|---|---|---|---|---|---|
| CUSUM-T1 | 75 % | 87 % | 65 % | 100 % | 0 % | 0.94 | 0.83 | 0.09 |
| CUSUM-T3 | 71 % | 73 % | 52 % | 91 % | 3 % | 0.76 | 0.54 | 0.13 |
| Tri-track OR | 88 % | 79 % | 70 % | 90 % | 1 % | 0.87 | 0.82 | 0.10 |
| MEWMA | 92 % | 77 % | 71 % | 87 % | 11 % | 0.85 | 0.82 | 0.08 |
| Hybrid | 93 % | 82 % | 76 % | 92 % | 6 % | 0.90 | 0.87 | 0.07 |
| SWORD | 75 % | 72 % | 54 % | 82 % | 2 % | 0.65 | 0.55 | 0.14 |
| LAD | 72 % | 77 % | 55 % | 91 % | 8 % | 0.75 | 0.53 | 0.11 |
| PCA-T2/SPE (telemetry) | 41 % | 54 % | 22 % | 81 % | 4 % | 0.49 | 0.43 | 0.23 |
| GNN encoder | 69 % | 79 % | 55 % | 92 % | 2 % | 0.86 | 0.73 | 0.12 |
| Hybrid (v2 + MEWMA fallback) | 93 % | 87 % | 81 % | 98 % | 0 % | 0.94 | 0.91 | 0.05 |
| Hybrid (rule of the paper) | 93 % | 73 % | 68 % | 87 % | 0 % | 0.81 | 0.78 | 0.11 |
| MEWMA (v2 + MEWMA fallback) | 92 % | 88 % | 81 % | 98 % | 0 % | 0.94 | 0.91 | 0.05 |

### Per transition, ARL0 target 10000: exact given detection / exact and detected

| Transition | Tri-track OR | MEWMA (v2 + MEWMA fallback) | Hybrid (rule of the paper) | Hybrid (v2 + MEWMA fallback) | LAD | SWORD |
|---|---|---|---|---|---|---|
| S1->S2 | 89 % / 89 % | 88 % / 88 % | 99 % / 99 % | 88 % / 88 % | 86 % / 86 % | 88 % / 88 % |
| S1->S3 | 100 % / 100 % | 100 % / 100 % | 83 % / 83 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % |
| S1->S4 | 58 % / 58 % | 58 % / 58 % | 92 % / 92 % | 58 % / 58 % | 56 % / 56 % | 32 % / 32 % |
| S1->S5 | 100 % / 100 % | 100 % / 94 % | 100 % / 100 % | 100 % / 100 % | 45 % / 28 % | 100 % / 92 % |
| S1->S6 | 80 % / 80 % | 76 % / 76 % | 2 % / 2 % | 76 % / 76 % | 80 % / 80 % | 64 % / 64 % |
| S1->S7 | - / 0 % | 100 % / 44 % | 100 % / 44 % | 100 % / 44 % | 6 % / 0 % | 0 % / 0 % |
| S1->S8 | 98 % / 98 % | 99 % / 99 % | 98 % / 98 % | 98 % / 98 % | 50 % / 1 % | 12 % / 0 % |
| S2->S3 | 31 % / 31 % | 87 % / 87 % | 26 % / 26 % | 85 % / 85 % | 92 % / 92 % | 58 % / 57 % |

### Confusion, ARL0 target 10000, Hybrid (v2 + MEWMA fallback)

- S1->S2: node_disruption 177, node_disruption+topology_reconfig 15, link_degradation+node_disruption 8
- S1->S3: link_degradation 199, topology_reconfig 1
- S1->S4: node_disruption 117, link_degradation+node_disruption 70, node_disruption+topology_reconfig 13
- S1->S5: topology_reconfig 200
- S1->S6: link_degradation+node_disruption 153, node_disruption 47
- S1->S7: missed 113, topology_reconfig 87
- S1->S8: telemetry_drift 197, topology_reconfig 2, link_degradation 1
- S2->S3: link_degradation 170, topology_reconfig 29, telemetry_drift 1

## 3. Closed management loop (Fog task queue)


### ARL0 target 1000 (strongest scalar policy on these data: Scalar-conservative (Hybrid alarms))

| Transition | Hybrid + diagnosis | Tri-track OR + diagnosis | MEWMA + diagnosis | Scalar-conservative (Hybrid alarms) | Scalar-aggressive (Hybrid alarms) | Scalar-conservative (CUSUM-T3 alarms) | Scalar-aggressive (CUSUM-T3 alarms) | Hybrid alarms + oracle diagnosis | Static | Full oracle |
|---|---|---|---|---|---|---|---|---|---|---|
| S1->S2 | 0.312 | 0.312 | 0.312 | 0.348 | 0.312 | 0.352 | 0.319 | 0.312 | 0.603 | 0.310 |
| S1->S3 | 0.320 | 0.280 | 0.330 | 0.307 | 0.959 | 0.291 | 0.958 | 0.281 | 0.913 | 0.267 |
| S1->S4 | 0.503 | 0.503 | 0.503 | 0.418 | 0.504 | 0.424 | 0.511 | 0.502 | 0.711 | 0.500 |
| S1->S5 | 0.047 | 0.041 | 0.064 | 0.183 | 0.042 | 0.186 | 0.048 | 0.042 | 0.352 | 0.039 |
| S1->S6 | 0.641 | 0.641 | 0.639 | 0.426 | 0.641 | 0.433 | 0.636 | 0.641 | 0.763 | 0.643 |
| S1->S7 | 0.382 | 0.547 | 0.377 | 0.355 | 0.385 | 0.536 | 0.539 | 0.381 | 0.548 | 0.330 |
| S1->S8 | 0.986 | 0.986 | 0.986 | 0.986 | 0.989 | 0.982 | 0.982 | 0.986 | 0.982 | 0.986 |
| S2->S3 | 0.460 | 0.382 | 0.456 | 0.381 | 0.988 | 0.320 | 0.988 | 0.317 | 0.988 | 0.281 |

Hybrid + diagnosis minus strongest scalar (SLA violations after the change; negative = better):

- S1->S2: -0.036 [-0.041; -0.031], Holm p = 4.84e-24
- S1->S3: +0.013 [+0.006; +0.021], Holm p = 0.00196
- S1->S4: +0.085 [+0.079; +0.091], Holm p = 1.76e-32
- S1->S5: -0.136 [-0.139; -0.131], Holm p = 1.28e-33
- S1->S6: +0.216 [+0.211; +0.220], Holm p = 1.15e-33
- S1->S7: +0.027 [+0.025; +0.030], Holm p = 4.1e-28
- S1->S8: +0.000 [+0.000; +0.000], Holm p = 0.00501
- S2->S3: +0.079 [+0.052; +0.108], Holm p = 7.19e-09

Incident indicators (pooled mean over transitions): unnecessary interventions per episode, wrong first repair, unresolved, mean time to the right mode:

- Hybrid + diagnosis: 0.071, 3 %, 6 %, 17.3 steps
- Tri-track OR + diagnosis: 0.006, 1 %, 14 %, 30.8 steps
- MEWMA + diagnosis: 0.086, 3 %, 6 %, 18.1 steps
- Scalar-conservative (Hybrid alarms): 0.098, 59 %, 62 %, 127.5 steps
- Scalar-aggressive (Hybrid alarms): 0.059, 35 %, 39 %, 81.0 steps
- Scalar-conservative (CUSUM-T3 alarms): 0.029, 50 %, 73 %, 150.3 steps
- Scalar-aggressive (CUSUM-T3 alarms): 0.024, 27 %, 49 %, 100.5 steps
- Hybrid alarms + oracle diagnosis: 0.000, 0 %, 2 %, 9.5 steps

### ARL0 target 10000 (strongest scalar policy on these data: Scalar-conservative (Hybrid alarms))

| Transition | Hybrid + diagnosis | Tri-track OR + diagnosis | MEWMA + diagnosis | Scalar-conservative (Hybrid alarms) | Scalar-aggressive (Hybrid alarms) | Scalar-conservative (CUSUM-T3 alarms) | Scalar-aggressive (CUSUM-T3 alarms) | Hybrid alarms + oracle diagnosis | Static | Full oracle |
|---|---|---|---|---|---|---|---|---|---|---|
| S1->S2 | 0.313 | 0.313 | 0.313 | 0.348 | 0.313 | 0.359 | 0.328 | 0.313 | 0.603 | 0.310 |
| S1->S3 | 0.299 | 0.284 | 0.308 | 0.293 | 0.950 | 0.295 | 0.942 | 0.288 | 0.913 | 0.267 |
| S1->S4 | 0.503 | 0.503 | 0.503 | 0.415 | 0.503 | 0.421 | 0.509 | 0.502 | 0.711 | 0.500 |
| S1->S5 | 0.047 | 0.042 | 0.085 | 0.184 | 0.044 | 0.245 | 0.155 | 0.044 | 0.352 | 0.039 |
| S1->S6 | 0.640 | 0.640 | 0.640 | 0.427 | 0.640 | 0.441 | 0.635 | 0.640 | 0.763 | 0.643 |
| S1->S7 | 0.471 | 0.548 | 0.470 | 0.456 | 0.471 | 0.548 | 0.548 | 0.471 | 0.548 | 0.330 |
| S1->S8 | 0.986 | 0.986 | 0.986 | 0.986 | 0.989 | 0.982 | 0.982 | 0.986 | 0.982 | 0.986 |
| S2->S3 | 0.429 | 0.785 | 0.418 | 0.330 | 0.988 | 0.335 | 0.988 | 0.326 | 0.988 | 0.281 |

Hybrid + diagnosis minus strongest scalar (SLA violations after the change; negative = better):

- S1->S2: -0.035 [-0.041; -0.030], Holm p = 1.46e-23
- S1->S3: +0.006 [+0.000; +0.014], Holm p = 0.136
- S1->S4: +0.088 [+0.082; +0.094], Holm p = 9.98e-33
- S1->S5: -0.137 [-0.140; -0.132], Holm p = 1.15e-33
- S1->S6: +0.213 [+0.209; +0.218], Holm p = 1.15e-33
- S1->S7: +0.015 [+0.012; +0.018], Holm p = 2.18e-15
- S1->S8: +0.000 [+0.000; +0.000], Holm p = 0.136
- S2->S3: +0.099 [+0.067; +0.133], Holm p = 1.1e-06

Incident indicators (pooled mean over transitions): unnecessary interventions per episode, wrong first repair, unresolved, mean time to the right mode:

- Hybrid + diagnosis: 0.008, 2 %, 9 %, 25.3 steps
- Tri-track OR + diagnosis: 0.000, 8 %, 21 %, 45.8 steps
- MEWMA + diagnosis: 0.009, 2 %, 10 %, 28.7 steps
- Scalar-conservative (Hybrid alarms): 0.014, 55 %, 62 %, 128.7 steps
- Scalar-aggressive (Hybrid alarms): 0.007, 37 %, 45 %, 92.1 steps
- Scalar-conservative (CUSUM-T3 alarms): 0.002, 46 %, 75 %, 154.2 steps
- Scalar-aggressive (CUSUM-T3 alarms): 0.001, 25 %, 54 %, 112.7 steps
- Hybrid alarms + oracle diagnosis: 0.000, 0 %, 7 %, 20.8 steps

## 4. Confirmation by two or more channels within 10 steps

| Target | Detector | P(C>=2 | false alarm, S1) | P(C>=2 | false alarm, S2) | confirmed false alarms/day S1 | P(C>=2 | true alarm) | confirmation latency |
|---|---|---|---|---|---|---|
| 1000 | Hybrid | 5 % (n=912) | 3 % (n=586) | 0.070 | 83 % (n=1575) | 2.29 |
| 1000 | Tri-track OR | 2 % (n=954) | 7 % (n=543) | 0.028 | 84 % (n=1404) | 4.86 |
| 10000 | Hybrid | 2 % (n=96) | 5 % (n=59) | 0.003 | 79 % (n=1487) | 2.72 |
| 10000 | Tri-track OR | 0 % (n=86) | 0 % (n=50) | 0.000 | 38 % (n=1400) | 5.31 |

## 5. State machine: see docs/state_machine.md (scalar re-implementation matches the batched code: True)

