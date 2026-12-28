# Revision experiments — summary (generated)

Preset `full`, topology `paper`, M=32, heartbeat loss p=0.05. Numbers below are copied from results.json.

Reading notes: a detection is the first alarm at or after the change; `miss` = no alarm within the post-change horizon, counted at the horizon in the censored mean. Any alarm counts, including chance alarms: a detector with ARL0 = L raises at least one chance alarm within H steps with probability about 1 - exp(-H/L) (about 63 % for H = L = 200), so delays near the horizon with large miss rates mean that the fault is essentially not detected. The heartbeat detector only sees node liveness; its columns for link, reconfiguration, rewiring and drift faults are chance alarms. Track 1 reads ground-truth liveness (no heartbeat loss), which favours the graph detectors against the heartbeat baseline on node faults.

## M1/M2 — ARL0 validation (independent streams)

### S1_nominal

| ARL0 target | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 100 | 98 [96, 100] | 98 [96, 100] | 102 [100, 105] | 111 [109, 114] | 114 [112, 117] | 104 [102, 106] | 278 [269, 287] |
| 200 | 202 [196, 207] | 197 [191, 202] | 210 [204, 216] | 217 [211, 223] | 215 [209, 221] | 208 [202, 214] | 278 [269, 287] |
| 500 | 491 [470, 513] | 480 [459, 501] | 527 [504, 552] | 535 [512, 561] | 521 [498, 545] | 548 [523, 574] | 5858 [5038, 6852] |
| 1000 | 983 [924, 1047] | 963 [906, 1025] | 1093 [1024, 1168] | 1075 [1008, 1148] | 1038 [974, 1107] | 1101 [1032, 1177] | 5858 [5038, 6852] |
| 2000 | 1937 [1776, 2117] | 1820 [1673, 1983] | 2340 [2128, 2581] | 2080 [1901, 2280] | 2000 [1831, 2189] | 2487 [2255, 2751] | 5858 [5038, 6852] |
| 5000 | 4267 [3752, 4874] | 5266 [4565, 6108] | 6111 [5239, 7173] | 5025 [4371, 5808] | 5562 [4802, 6479] | 6188 [5300, 7270] | 5858 [5038, 6852] |
| 10000 | 8839 [7346, 10735] | 10532 [8606, 13033] | 11647 [9419, 14581] | 12073 [9727, 15180] | 11512 [9321, 14392] | 12222 [9834, 15390] | 99000 [53833, 206448] |

### S2_churn

| ARL0 target | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) |
|---|---|---|---|---|---|---|
| 100 | 102 [100, 105] | 91 [89, 94] | 110 [107, 113] | 120 [116, 123] | 119 [116, 123] | 103 [100, 105] |
| 200 | 217 [209, 225] | 181 [175, 188] | 239 [230, 249] | 228 [220, 237] | 228 [219, 237] | 198 [191, 205] |
| 500 | 516 [487, 547] | 421 [400, 444] | 556 [523, 591] | 542 [511, 576] | 589 [554, 627] | 514 [485, 545] |
| 1000 | 975 [901, 1058] | 930 [860, 1006] | 1193 [1092, 1305] | 1117 [1026, 1218] | 1094 [1006, 1192] | 1044 [962, 1135] |
| 2000 | 1880 [1684, 2106] | 1904 [1704, 2134] | 2712 [2376, 3111] | 2267 [2009, 2569] | 2357 [2083, 2678] | 2208 [1959, 2498] |
| 5000 | 4433 [3743, 5291] | 4869 [4078, 5863] | 7816 [6244, 9920] | 6674 [5424, 8311] | 6319 [5164, 7820] | 6387 [5214, 7913] |
| 10000 | 12122 [9169, 16386] | 9900 [7691, 12973] | 14488 [10679, 20189] | 14488 [10679, 20189] | 11880 [9011, 16006] | 16500 [11918, 23558] |

Wall-clock equivalent of the Tri-track S1 ARL0 (examples, the step length is not fixed by the simulator):

| ARL0 target | measured ARL0 (steps) | at 25 ms/step | at 1 s/step |
|---|---|---|---|
| 100 | 114 | 2.9 s | 1.9 min |
| 200 | 215 | 5.4 s | 3.6 min |
| 500 | 521 | 13.0 s | 8.7 min |
| 1000 | 1038 | 25.9 s | 17.3 min |
| 2000 | 2000 | 50.0 s | 33.3 min |
| 5000 | 5562 | 139.0 s | 92.7 min |
| 10000 | 11512 | 287.8 s | 191.9 min |

## M1 — Mean detection delay (steps, censored at 200 post-change steps) vs ARL0 target

### S1->S2

| ARL0 target | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 100 | 0.43 (miss 0%) | 1.87 (miss 0%) | 2.27 (miss 0%) | 0.57 (miss 0%) | 0.57 (miss 0%) | 0.78 (miss 0%) | 2.08 (miss 0%) |
| 200 | 0.32 (miss 0%) | 3.54 (miss 0%) | 3.02 (miss 0%) | 0.42 (miss 0%) | 0.76 (miss 0%) | 0.77 (miss 0%) | 2.08 (miss 0%) |
| 500 | 0.49 (miss 0%) | 7.17 (miss 0%) | 4.05 (miss 0%) | 0.76 (miss 0%) | 1.12 (miss 0%) | 1.29 (miss 0%) | 2.96 (miss 0%) |
| 1000 | 0.70 (miss 0%) | 22.00 (miss 6%) | 5.17 (miss 0%) | 0.97 (miss 0%) | 1.16 (miss 0%) | 1.62 (miss 0%) | 2.96 (miss 0%) |
| 2000 | 0.96 (miss 0%) | 51.27 (miss 20%) | 6.43 (miss 0%) | 1.17 (miss 0%) | 1.44 (miss 0%) | 2.38 (miss 0%) | 2.96 (miss 0%) |
| 5000 | 1.31 (miss 0%) | 105.33 (miss 48%) | 8.41 (miss 0%) | 1.48 (miss 0%) | 1.72 (miss 0%) | 3.33 (miss 0%) | 2.96 (miss 0%) |
| 10000 | 1.48 (miss 0%) | 145.86 (miss 70%) | 10.47 (miss 0%) | 1.78 (miss 0%) | 1.85 (miss 0%) | 4.30 (miss 0%) | 3.99 (miss 0%) |

### S1->S3

| ARL0 target | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 100 | 3.17 (miss 0%) | 3.66 (miss 0%) | 4.42 (miss 0%) | 3.81 (miss 0%) | 4.30 (miss 0%) | 4.05 (miss 0%) | 143.18 (miss 48%) |
| 200 | 3.92 (miss 0%) | 5.89 (miss 0%) | 5.89 (miss 0%) | 4.60 (miss 0%) | 5.21 (miss 0%) | 5.28 (miss 0%) | 143.18 (miss 48%) |
| 500 | 5.08 (miss 0%) | 10.45 (miss 0%) | 8.04 (miss 0%) | 6.00 (miss 0%) | 6.68 (miss 0%) | 7.55 (miss 0%) | 196.50 (miss 97%) |
| 1000 | 6.14 (miss 0%) | 14.29 (miss 0%) | 9.88 (miss 0%) | 7.19 (miss 0%) | 7.82 (miss 0%) | 9.37 (miss 0%) | 196.50 (miss 97%) |
| 2000 | 7.28 (miss 0%) | 18.84 (miss 0%) | 12.10 (miss 0%) | 8.35 (miss 0%) | 8.96 (miss 0%) | 11.75 (miss 0%) | 196.50 (miss 97%) |
| 5000 | 8.74 (miss 0%) | 24.67 (miss 0%) | 15.26 (miss 0%) | 9.79 (miss 0%) | 10.77 (miss 0%) | 15.05 (miss 0%) | 196.50 (miss 97%) |
| 10000 | 9.88 (miss 0%) | 28.61 (miss 0%) | 18.14 (miss 0%) | 11.21 (miss 0%) | 11.56 (miss 0%) | 18.27 (miss 0%) | 200.00 (miss 100%) |

### S1->S4

| ARL0 target | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 100 | 0.38 (miss 0%) | 1.46 (miss 0%) | 1.83 (miss 0%) | 0.28 (miss 0%) | 0.34 (miss 0%) | 0.47 (miss 0%) | 2.01 (miss 0%) |
| 200 | 0.12 (miss 0%) | 2.63 (miss 0%) | 2.31 (miss 0%) | 0.22 (miss 0%) | 0.48 (miss 0%) | 0.63 (miss 0%) | 2.01 (miss 0%) |
| 500 | 0.31 (miss 0%) | 5.14 (miss 0%) | 3.11 (miss 0%) | 0.46 (miss 0%) | 0.75 (miss 0%) | 1.08 (miss 0%) | 2.87 (miss 0%) |
| 1000 | 0.46 (miss 0%) | 7.36 (miss 0%) | 3.81 (miss 0%) | 0.84 (miss 0%) | 1.03 (miss 0%) | 1.45 (miss 0%) | 2.87 (miss 0%) |
| 2000 | 0.82 (miss 0%) | 9.98 (miss 0%) | 4.64 (miss 0%) | 1.11 (miss 0%) | 1.16 (miss 0%) | 2.10 (miss 0%) | 2.87 (miss 0%) |
| 5000 | 1.10 (miss 0%) | 20.00 (miss 3%) | 5.62 (miss 0%) | 1.25 (miss 0%) | 1.45 (miss 0%) | 2.83 (miss 0%) | 2.87 (miss 0%) |
| 10000 | 1.25 (miss 0%) | 48.19 (miss 17%) | 6.46 (miss 0%) | 1.55 (miss 0%) | 1.61 (miss 0%) | 3.56 (miss 0%) | 3.88 (miss 0%) |

### S1->S5

| ARL0 target | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 100 | 0.51 (miss 0%) | 0.35 (miss 0%) | 0.45 (miss 0%) | 0.33 (miss 0%) | 0.28 (miss 0%) | 0.53 (miss 0%) | 148.50 (miss 49%) |
| 200 | 0.15 (miss 0%) | 0.56 (miss 0%) | 0.59 (miss 0%) | 0.21 (miss 0%) | 0.15 (miss 0%) | 0.33 (miss 0%) | 148.50 (miss 49%) |
| 500 | 0.06 (miss 0%) | 2.69 (miss 0%) | 1.73 (miss 0%) | 0.22 (miss 0%) | 0.28 (miss 0%) | 1.25 (miss 0%) | 196.78 (miss 98%) |
| 1000 | 0.18 (miss 0%) | 5.40 (miss 0%) | 3.10 (miss 0%) | 0.44 (miss 0%) | 0.65 (miss 0%) | 2.12 (miss 0%) | 196.78 (miss 98%) |
| 2000 | 0.42 (miss 0%) | 10.71 (miss 0%) | 7.21 (miss 1%) | 0.82 (miss 0%) | 0.98 (miss 0%) | 3.71 (miss 0%) | 196.78 (miss 98%) |
| 5000 | 0.90 (miss 0%) | 27.02 (miss 3%) | 24.91 (miss 8%) | 1.25 (miss 0%) | 1.43 (miss 0%) | 7.31 (miss 0%) | 196.78 (miss 98%) |
| 10000 | 1.21 (miss 0%) | 47.62 (miss 7%) | 73.41 (miss 32%) | 1.60 (miss 0%) | 1.75 (miss 0%) | 23.83 (miss 6%) | 200.00 (miss 100%) |

### S1->S6

| ARL0 target | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 100 | 0.53 (miss 0%) | 1.67 (miss 0%) | 2.52 (miss 0%) | 0.77 (miss 0%) | 1.04 (miss 0%) | 0.72 (miss 0%) | 2.12 (miss 0%) |
| 200 | 0.70 (miss 0%) | 3.23 (miss 0%) | 3.46 (miss 0%) | 0.77 (miss 0%) | 1.13 (miss 0%) | 1.24 (miss 0%) | 2.12 (miss 0%) |
| 500 | 0.94 (miss 0%) | 6.62 (miss 0%) | 4.78 (miss 0%) | 1.32 (miss 0%) | 1.49 (miss 0%) | 2.00 (miss 0%) | 2.97 (miss 0%) |
| 1000 | 1.32 (miss 0%) | 10.43 (miss 0%) | 5.88 (miss 0%) | 1.57 (miss 0%) | 1.76 (miss 0%) | 2.69 (miss 0%) | 2.97 (miss 0%) |
| 2000 | 1.57 (miss 0%) | 15.38 (miss 0%) | 7.30 (miss 0%) | 1.97 (miss 0%) | 2.21 (miss 0%) | 3.65 (miss 0%) | 2.97 (miss 0%) |
| 5000 | 2.02 (miss 0%) | 26.73 (miss 1%) | 9.28 (miss 0%) | 2.40 (miss 0%) | 2.63 (miss 0%) | 4.93 (miss 0%) | 2.97 (miss 0%) |
| 10000 | 2.40 (miss 0%) | 40.94 (miss 3%) | 11.11 (miss 0%) | 2.79 (miss 0%) | 2.96 (miss 0%) | 6.20 (miss 0%) | 4.01 (miss 0%) |

### S1->S7

| ARL0 target | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 100 | 175.63 (miss 80%) | 132.86 (miss 66%) | 72.33 (miss 35%) | 120.24 (miss 58%) | 137.25 (miss 68%) | 93.83 (miss 46%) | 139.88 (miss 49%) |
| 200 | 193.13 (miss 94%) | 158.99 (miss 79%) | 121.11 (miss 60%) | 165.37 (miss 82%) | 176.04 (miss 88%) | 142.53 (miss 70%) | 139.88 (miss 49%) |
| 500 | 200.00 (miss 100%) | 186.65 (miss 93%) | 176.94 (miss 88%) | 192.34 (miss 96%) | 191.49 (miss 96%) | 182.68 (miss 91%) | 192.56 (miss 94%) |
| 1000 | 200.00 (miss 100%) | 194.26 (miss 97%) | 191.35 (miss 96%) | 195.22 (miss 98%) | 196.30 (miss 98%) | 194.19 (miss 97%) | 192.56 (miss 94%) |
| 2000 | 200.00 (miss 100%) | 198.19 (miss 99%) | 195.22 (miss 98%) | 199.05 (miss 100%) | 199.06 (miss 100%) | 195.23 (miss 98%) | 192.56 (miss 94%) |
| 5000 | 199.00 (miss 100%) | 200.00 (miss 100%) | 199.06 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 199.06 (miss 100%) | 192.56 (miss 94%) |
| 10000 | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 199.09 (miss 100%) |

### S1->S8

| ARL0 target | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 100 | 0.41 (miss 0%) | 5.33 (miss 0%) | 103.36 (miss 28%) | 0.62 (miss 0%) | 0.65 (miss 0%) | 1.43 (miss 0%) | 139.57 (miss 48%) |
| 200 | 0.15 (miss 0%) | 6.35 (miss 0%) | 142.65 (miss 51%) | 0.94 (miss 0%) | 1.24 (miss 0%) | 1.94 (miss 0%) | 139.57 (miss 48%) |
| 500 | 0.97 (miss 0%) | 9.03 (miss 0%) | 170.06 (miss 72%) | 1.04 (miss 0%) | 1.09 (miss 0%) | 2.02 (miss 0%) | 197.93 (miss 96%) |
| 1000 | 0.99 (miss 0%) | 13.47 (miss 1%) | 183.91 (miss 84%) | 1.03 (miss 0%) | 1.05 (miss 0%) | 2.92 (miss 0%) | 197.93 (miss 96%) |
| 2000 | 1.03 (miss 0%) | 25.67 (miss 5%) | 193.46 (miss 93%) | 0.99 (miss 0%) | 1.26 (miss 0%) | 3.02 (miss 0%) | 197.93 (miss 96%) |
| 5000 | 1.05 (miss 0%) | 77.05 (miss 29%) | 198.04 (miss 97%) | 1.89 (miss 0%) | 1.99 (miss 0%) | 3.97 (miss 0%) | 197.93 (miss 96%) |
| 10000 | 1.89 (miss 0%) | 148.92 (miss 68%) | 198.76 (miss 99%) | 2.02 (miss 0%) | 1.98 (miss 0%) | 4.97 (miss 0%) | 200.00 (miss 100%) |

### S2->S3

| ARL0 target | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) |
|---|---|---|---|---|---|---|
| 100 | 192.09 (miss 96%) | 10.82 (miss 0%) | 10.01 (miss 0%) | 10.63 (miss 0%) | 10.86 (miss 0%) | 11.16 (miss 0%) |
| 200 | 196.01 (miss 98%) | 12.07 (miss 0%) | 10.86 (miss 0%) | 11.43 (miss 0%) | 11.57 (miss 0%) | 11.48 (miss 0%) |
| 500 | 195.06 (miss 98%) | 13.29 (miss 0%) | 11.99 (miss 0%) | 12.47 (miss 0%) | 13.00 (miss 0%) | 12.02 (miss 0%) |
| 1000 | 196.04 (miss 98%) | 14.05 (miss 0%) | 12.77 (miss 0%) | 13.49 (miss 0%) | 13.85 (miss 0%) | 12.70 (miss 0%) |
| 2000 | 197.06 (miss 98%) | 14.82 (miss 0%) | 13.69 (miss 0%) | 15.59 (miss 1%) | 15.06 (miss 0%) | 13.10 (miss 0%) |
| 5000 | 200.00 (miss 100%) | 15.98 (miss 0%) | 16.01 (miss 1%) | 17.00 (miss 1%) | 16.36 (miss 0%) | 13.78 (miss 0%) |
| 10000 | 200.00 (miss 100%) | 17.05 (miss 0%) | 17.00 (miss 1%) | 21.73 (miss 3%) | 17.59 (miss 0%) | 14.19 (miss 0%) |

## M3 — Mean delay vs fault intensity (steps, censored at 200)

### ARL0 target 200

**S2_churn** (nodes toggled per step (fraction))

| intensity | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 0.005 | 7.17 (miss 0%) | 105.00 (miss 38%) | 56.37 (miss 2%) | 8.15 (miss 0%) | 8.97 (miss 0%) | 12.35 (miss 0%) | 7.97 (miss 0%) |
| 0.01 | 3.58 (miss 0%) | 45.69 (miss 14%) | 22.69 (miss 0%) | 4.58 (miss 0%) | 5.05 (miss 0%) | 6.14 (miss 0%) | 4.66 (miss 0%) |
| 0.02 | 1.77 (miss 0%) | 19.98 (miss 4%) | 11.21 (miss 0%) | 2.15 (miss 0%) | 2.48 (miss 0%) | 2.92 (miss 0%) | 2.95 (miss 0%) |
| 0.05 | 0.84 (miss 0%) | 5.41 (miss 0%) | 5.26 (miss 0%) | 1.12 (miss 0%) | 1.36 (miss 0%) | 1.48 (miss 0%) | 2.33 (miss 0%) |
| 0.1 | 0.21 (miss 0%) | 2.87 (miss 0%) | 2.60 (miss 0%) | 0.39 (miss 0%) | 0.38 (miss 0%) | 0.53 (miss 0%) | 2.13 (miss 0%) |

**S3_link_degradation** (edge failure prob. per step)

| intensity | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 0.005 | 120.65 (miss 44%) | 153.41 (miss 69%) | 114.06 (miss 12%) | 106.68 (miss 14%) | 108.55 (miss 19%) | 113.48 (miss 11%) | 136.97 (miss 45%) |
| 0.01 | 32.43 (miss 3%) | 72.39 (miss 24%) | 49.35 (miss 0%) | 29.33 (miss 0%) | 32.76 (miss 0%) | 46.59 (miss 0%) | 141.97 (miss 48%) |
| 0.02 | 11.83 (miss 0%) | 26.04 (miss 2%) | 20.00 (miss 0%) | 13.38 (miss 0%) | 14.13 (miss 0%) | 18.16 (miss 0%) | 132.67 (miss 44%) |
| 0.04 | 5.88 (miss 0%) | 8.54 (miss 0%) | 9.16 (miss 0%) | 6.84 (miss 0%) | 7.53 (miss 0%) | 8.40 (miss 0%) | 142.69 (miss 50%) |
| 0.06 | 4.10 (miss 0%) | 5.96 (miss 0%) | 6.75 (miss 0%) | 4.86 (miss 0%) | 5.42 (miss 0%) | 6.14 (miss 0%) | 138.09 (miss 45%) |

**S5_reconfig** (density multiplier)

| intensity | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 1.1 | 6.09 (miss 0%) | 14.54 (miss 0%) | 43.84 (miss 9%) | 8.35 (miss 0%) | 12.01 (miss 0%) | 28.30 (miss 6%) | 144.09 (miss 49%) |
| 1.25 | 1.84 (miss 0%) | 8.12 (miss 0%) | 41.17 (miss 13%) | 3.28 (miss 0%) | 4.53 (miss 0%) | 20.02 (miss 4%) | 144.35 (miss 45%) |
| 1.5 | 0.56 (miss 0%) | 1.79 (miss 0%) | 12.82 (miss 5%) | 0.82 (miss 0%) | 1.13 (miss 0%) | 2.44 (miss 0%) | 145.19 (miss 53%) |
| 1.75 | 0.30 (miss 0%) | 0.85 (miss 0%) | 1.04 (miss 0%) | 0.23 (miss 0%) | 0.23 (miss 0%) | 0.48 (miss 0%) | 140.89 (miss 43%) |
| 2.0 | 0.17 (miss 0%) | 0.68 (miss 0%) | 0.63 (miss 0%) | 0.22 (miss 0%) | 0.34 (miss 0%) | 0.42 (miss 0%) | 139.65 (miss 48%) |

**S7_isodensity_rewiring** (cross-zone edges rewired per step)

| intensity | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 0.02 | 190.72 (miss 94%) | 171.00 (miss 84%) | 152.41 (miss 74%) | 171.99 (miss 84%) | 178.79 (miss 88%) | 161.99 (miss 79%) | 131.71 (miss 39%) |
| 0.05 | 194.62 (miss 96%) | 163.82 (miss 80%) | 165.22 (miss 81%) | 177.77 (miss 88%) | 176.08 (miss 87%) | 169.53 (miss 84%) | 145.56 (miss 50%) |
| 0.1 | 192.40 (miss 94%) | 160.72 (miss 79%) | 146.94 (miss 72%) | 171.22 (miss 84%) | 176.85 (miss 88%) | 159.56 (miss 78%) | 144.15 (miss 53%) |
| 0.3 | 187.76 (miss 91%) | 155.41 (miss 77%) | 140.29 (miss 69%) | 170.29 (miss 84%) | 173.35 (miss 86%) | 148.90 (miss 74%) | 142.53 (miss 50%) |
| 0.6 | 196.64 (miss 98%) | 158.82 (miss 79%) | 120.11 (miss 59%) | 157.62 (miss 78%) | 168.44 (miss 84%) | 134.75 (miss 66%) | 142.26 (miss 52%) |

**S8_telemetry_drift** (telemetry drift per step)

| intensity | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 0.0025 | 4.00 (miss 0%) | 44.44 (miss 0%) | 145.31 (miss 52%) | 4.62 (miss 0%) | 5.07 (miss 0%) | 8.18 (miss 0%) | 141.83 (miss 49%) |
| 0.005 | 2.58 (miss 0%) | 25.14 (miss 0%) | 152.38 (miss 58%) | 3.23 (miss 0%) | 3.67 (miss 0%) | 5.67 (miss 0%) | 144.40 (miss 50%) |
| 0.01 | 1.66 (miss 0%) | 15.18 (miss 0%) | 144.79 (miss 56%) | 2.13 (miss 0%) | 2.37 (miss 0%) | 3.91 (miss 0%) | 135.50 (miss 44%) |
| 0.02 | 1.18 (miss 0%) | 9.85 (miss 0%) | 147.57 (miss 57%) | 1.23 (miss 0%) | 1.26 (miss 0%) | 2.63 (miss 0%) | 146.31 (miss 50%) |
| 0.04 | 0.12 (miss 0%) | 6.24 (miss 0%) | 147.87 (miss 53%) | 1.16 (miss 0%) | 1.29 (miss 0%) | 1.95 (miss 0%) | 146.37 (miss 50%) |

### ARL0 target 10000

**S2_churn** (nodes toggled per step (fraction))

| intensity | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 0.005 | 14.68 (miss 0%) | 199.19 (miss 100%) | 128.75 (miss 26%) | 16.14 (miss 0%) | 16.51 (miss 0%) | 33.67 (miss 0%) | 10.29 (miss 0%) |
| 0.01 | 8.30 (miss 0%) | 194.37 (miss 96%) | 55.57 (miss 0%) | 9.27 (miss 0%) | 9.49 (miss 0%) | 18.23 (miss 0%) | 6.63 (miss 0%) |
| 0.02 | 4.57 (miss 0%) | 174.96 (miss 85%) | 29.50 (miss 0%) | 5.19 (miss 0%) | 5.35 (miss 0%) | 10.71 (miss 0%) | 4.86 (miss 0%) |
| 0.05 | 2.51 (miss 0%) | 158.21 (miss 76%) | 15.19 (miss 0%) | 2.92 (miss 0%) | 3.04 (miss 0%) | 6.20 (miss 0%) | 4.29 (miss 0%) |
| 0.1 | 1.31 (miss 0%) | 151.53 (miss 72%) | 9.70 (miss 0%) | 1.55 (miss 0%) | 1.67 (miss 0%) | 3.90 (miss 0%) | 4.00 (miss 0%) |

**S3_link_degradation** (edge failure prob. per step)

| intensity | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 0.005 | 196.16 (miss 97%) | 199.28 (miss 100%) | 188.16 (miss 72%) | 192.61 (miss 84%) | 194.37 (miss 88%) | 188.45 (miss 71%) | 200.00 (miss 100%) |
| 0.01 | 94.42 (miss 28%) | 200.00 (miss 100%) | 103.30 (miss 0%) | 79.17 (miss 1%) | 83.39 (miss 1%) | 102.75 (miss 1%) | 199.25 (miss 100%) |
| 0.02 | 29.72 (miss 3%) | 161.69 (miss 45%) | 48.69 (miss 0%) | 29.39 (miss 0%) | 30.61 (miss 0%) | 48.49 (miss 0%) | 199.97 (miss 100%) |
| 0.04 | 13.76 (miss 0%) | 69.78 (miss 1%) | 24.92 (miss 0%) | 15.59 (miss 0%) | 16.10 (miss 0%) | 25.02 (miss 0%) | 199.69 (miss 100%) |
| 0.06 | 10.05 (miss 0%) | 40.81 (miss 0%) | 18.94 (miss 0%) | 11.35 (miss 0%) | 11.80 (miss 0%) | 19.00 (miss 0%) | 198.40 (miss 99%) |

**S5_reconfig** (density multiplier)

| intensity | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 1.1 | 61.70 (miss 3%) | 196.28 (miss 96%) | 188.24 (miss 84%) | 77.17 (miss 3%) | 82.25 (miss 5%) | 188.16 (miss 84%) | 200.00 (miss 100%) |
| 1.25 | 19.16 (miss 0%) | 193.72 (miss 90%) | 191.56 (miss 92%) | 28.95 (miss 0%) | 31.55 (miss 0%) | 191.57 (miss 92%) | 200.00 (miss 100%) |
| 1.5 | 4.67 (miss 0%) | 166.24 (miss 72%) | 191.24 (miss 94%) | 7.00 (miss 0%) | 7.75 (miss 0%) | 188.66 (miss 93%) | 199.45 (miss 100%) |
| 1.75 | 1.89 (miss 0%) | 92.60 (miss 26%) | 137.59 (miss 66%) | 2.56 (miss 0%) | 2.71 (miss 0%) | 92.34 (miss 41%) | 200.00 (miss 100%) |
| 2.0 | 1.20 (miss 0%) | 51.81 (miss 8%) | 80.19 (miss 36%) | 1.65 (miss 0%) | 1.79 (miss 0%) | 26.64 (miss 7%) | 200.00 (miss 100%) |

**S7_isodensity_rewiring** (cross-zone edges rewired per step)

| intensity | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 0.02 | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) |
| 0.05 | 200.00 (miss 100%) | 200.00 (miss 100%) | 199.13 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) |
| 0.1 | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) |
| 0.3 | 200.00 (miss 100%) | 200.00 (miss 100%) | 198.16 (miss 99%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 198.20 (miss 99%) | 200.00 (miss 100%) |
| 0.6 | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 200.00 (miss 100%) | 199.02 (miss 100%) |

**S8_telemetry_drift** (telemetry drift per step)

| intensity | CUSUM-T1 | CUSUM-T2 | CUSUM-T3 (Spec) | OR(T1,T3) @a/2 | Tri-track @a/3 | Concat-z(T1+T3) | Heartbeat |
|---|---|---|---|---|---|---|---|
| 0.0025 | 7.45 (miss 0%) | 185.63 (miss 88%) | 198.67 (miss 98%) | 8.15 (miss 0%) | 8.33 (miss 0%) | 20.20 (miss 0%) | 199.11 (miss 100%) |
| 0.005 | 5.14 (miss 0%) | 172.46 (miss 78%) | 199.01 (miss 99%) | 5.87 (miss 0%) | 5.96 (miss 0%) | 13.86 (miss 0%) | 200.00 (miss 100%) |
| 0.01 | 3.73 (miss 0%) | 150.34 (miss 67%) | 197.28 (miss 98%) | 3.98 (miss 0%) | 4.00 (miss 0%) | 9.87 (miss 0%) | 199.67 (miss 100%) |
| 0.02 | 2.34 (miss 0%) | 141.63 (miss 63%) | 199.28 (miss 100%) | 2.96 (miss 0%) | 2.97 (miss 0%) | 6.98 (miss 0%) | 200.00 (miss 100%) |
| 0.04 | 1.86 (miss 0%) | 151.54 (miss 70%) | 200.00 (miss 100%) | 1.99 (miss 0%) | 1.99 (miss 0%) | 4.98 (miss 0%) | 200.00 (miss 100%) |

## M5 — S2->S3 with online re-calibration (ct=150, 200 post-change steps)

Offline S2 calibration = paper protocol (thresholds fitted on held-out S2 streams). S1 thresholds = no knowledge of S2. Online W = re-calibration after each alarm with a W-step blind window.

### ARL0 target 200

| method | variant | mean delay | miss | pre-change FA (after adaptation) | ARL0 on S2 [Garwood 95%] |
|---|---|---|---|---|---|
| CUSUM-T1 | offline_S2_calibration | 189.13 | 94% | 104 | 216 [202, 230] |
| CUSUM-T1 | S1_thresholds_no_recal | 2.00 | 0% | 2400 | 11 [11, 11] |
| CUSUM-T1 | online_recal_W20 | 189.72 | 94% | 190 | 400 [366, 438] |
| CUSUM-T1 | online_recal_W40 | 194.03 | 97% | 113 | 410 [375, 450] |
| CUSUM-T1 | online_recal_W80 | 192.02 | 96% | 61 | 352 [323, 383] |
| CUSUM-T3 (Spec) | offline_S2_calibration | 11.89 | 0% | 101 | 205 [192, 218] |
| CUSUM-T3 (Spec) | S1_thresholds_no_recal | 2.01 | 0% | 2400 | 11 [11, 11] |
| CUSUM-T3 (Spec) | online_recal_W20 | 19.58 | 4% | 124 | 756 [670, 858] |
| CUSUM-T3 (Spec) | online_recal_W40 | 29.97 | 9% | 63 | 915 [799, 1051] |
| CUSUM-T3 (Spec) | online_recal_W80 | 31.59 | 10% | 21 | 994 [863, 1152] |
| OR(T1,T3) @a/2 | offline_S2_calibration | 12.13 | 0% | 107 | 211 [198, 225] |
| OR(T1,T3) @a/2 | S1_thresholds_no_recal | 2.00 | 0% | 2400 | 11 [11, 11] |
| OR(T1,T3) @a/2 | online_recal_W20 | 22.89 | 6% | 191 | 322 [298, 349] |
| OR(T1,T3) @a/2 | online_recal_W40 | 32.19 | 10% | 84 | 527 [476, 585] |
| OR(T1,T3) @a/2 | online_recal_W80 | 48.10 | 19% | 38 | 599 [537, 671] |
| Tri-track @a/3 | offline_S2_calibration | 12.04 | 0% | 117 | 218 [204, 233] |
| Tri-track @a/3 | S1_thresholds_no_recal | 2.00 | 0% | 2400 | 11 [11, 11] |
| Tri-track @a/3 | online_recal_W20 | 15.15 | 2% | 171 | 342 [315, 372] |
| Tri-track @a/3 | online_recal_W40 | 22.87 | 6% | 68 | 700 [622, 790] |
| Tri-track @a/3 | online_recal_W80 | 36.38 | 12% | 25 | 859 [753, 985] |

### ARL0 target 1000

| method | variant | mean delay | miss | pre-change FA (after adaptation) | ARL0 on S2 [Garwood 95%] |
|---|---|---|---|---|---|
| CUSUM-T1 | offline_S2_calibration | 194.15 | 97% | 24 | 1112 [960, 1296] |
| CUSUM-T1 | S1_thresholds_no_recal | 2.00 | 0% | 2400 | 11 [11, 11] |
| CUSUM-T1 | online_recal_W20 | 190.16 | 95% | 80 | 1567 [1315, 1883] |
| CUSUM-T1 | online_recal_W40 | 192.18 | 96% | 33 | 1795 [1487, 2189] |
| CUSUM-T1 | online_recal_W80 | 192.19 | 96% | 13 | 2110 [1717, 2624] |
| CUSUM-T3 (Spec) | offline_S2_calibration | 13.79 | 0% | 22 | 861 [757, 984] |
| CUSUM-T3 (Spec) | S1_thresholds_no_recal | 2.75 | 0% | 2397 | 11 [11, 11] |
| CUSUM-T3 (Spec) | online_recal_W20 | 36.84 | 12% | 27 | 2968 [2333, 3838] |
| CUSUM-T3 (Spec) | online_recal_W40 | 32.78 | 9% | 8 | 7458 [5090, 11417] |
| CUSUM-T3 (Spec) | online_recal_W80 | 32.38 | 8% | 3 | 11171 [6977, 19176] |
| OR(T1,T3) @a/2 | offline_S2_calibration | 14.27 | 0% | 22 | 921 [806, 1058] |
| OR(T1,T3) @a/2 | S1_thresholds_no_recal | 2.02 | 0% | 2400 | 11 [11, 11] |
| OR(T1,T3) @a/2 | online_recal_W20 | 64.09 | 26% | 72 | 1324 [1127, 1566] |
| OR(T1,T3) @a/2 | online_recal_W40 | 66.91 | 27% | 20 | 2281 [1845, 2856] |
| OR(T1,T3) @a/2 | online_recal_W80 | 74.72 | 31% | 8 | 3583 [2739, 4783] |
| Tri-track @a/3 | offline_S2_calibration | 14.51 | 0% | 25 | 880 [772, 1007] |
| Tri-track @a/3 | S1_thresholds_no_recal | 2.06 | 0% | 2400 | 11 [11, 11] |
| Tri-track @a/3 | online_recal_W20 | 24.91 | 5% | 68 | 1389 [1178, 1651] |
| Tri-track @a/3 | online_recal_W40 | 26.54 | 5% | 15 | 3030 [2373, 3934] |
| Tri-track @a/3 | online_recal_W80 | 28.82 | 5% | 5 | 4997 [3641, 7062] |

### ARL0 target 10000

| method | variant | mean delay | miss | pre-change FA (after adaptation) | ARL0 on S2 [Garwood 95%] |
|---|---|---|---|---|---|
| CUSUM-T1 | offline_S2_calibration | 199.04 | 100% | 2 | 12375 [7620, 21650] |
| CUSUM-T1 | S1_thresholds_no_recal | 2.37 | 0% | 2400 | 11 [11, 11] |
| CUSUM-T1 | online_recal_W20 | 190.25 | 95% | 22 | 3841 [2921, 5159] |
| CUSUM-T1 | online_recal_W40 | 197.13 | 98% | 6 | 5703 [4081, 8235] |
| CUSUM-T1 | online_recal_W80 | 200.00 | 100% | 2 | 10550 [6675, 17801] |
| CUSUM-T3 (Spec) | offline_S2_calibration | 17.12 | 0% | 2 | 9429 [6168, 15232] |
| CUSUM-T3 (Spec) | S1_thresholds_no_recal | 7.03 | 0% | 1714 | 16 [15, 16] |
| CUSUM-T3 (Spec) | online_recal_W20 | 138.21 | 66% | 2 | 15065 [8810, 28294] |
| CUSUM-T3 (Spec) | online_recal_W40 | 160.86 | 78% | 0 | 96924 [26831, 800333] |
| CUSUM-T3 (Spec) | online_recal_W80 | 184.41 | 91% | 0 | no alarm in 189848 steps, > 51465 |
| OR(T1,T3) @a/2 | offline_S2_calibration | 19.18 | 1% | 4 | 9429 [6168, 15232] |
| OR(T1,T3) @a/2 | S1_thresholds_no_recal | 3.13 | 0% | 2399 | 11 [11, 11] |
| OR(T1,T3) @a/2 | online_recal_W20 | 168.61 | 82% | 14 | 3110 [2430, 4047] |
| OR(T1,T3) @a/2 | online_recal_W40 | 194.65 | 97% | 3 | 8079 [5430, 12610] |
| OR(T1,T3) @a/2 | online_recal_W80 | 199.12 | 100% | 1 | 18990 [10326, 39601] |
| Tri-track @a/3 | offline_S2_calibration | 18.30 | 0% | 4 | 11000 [6960, 18560] |
| Tri-track @a/3 | S1_thresholds_no_recal | 3.54 | 0% | 2398 | 11 [11, 11] |
| Tri-track @a/3 | online_recal_W20 | 61.44 | 21% | 13 | 2924 [2302, 3773] |
| Tri-track @a/3 | online_recal_W40 | 107.54 | 46% | 2 | 9233 [6040, 14916] |
| Tri-track @a/3 | online_recal_W80 | 137.46 | 63% | 0 | 27129 [13167, 67475] |

## M4 — Trace-driven evaluation (random_waypoint_emulator; fault at step 200, delays censored at 100 steps)

### ARL0 target 200

| method | measured ARL0 [Garwood 95%] | node_crash | link_degradation | partition | telemetry_drift |
|---|---|---|---|---|---|
| CUSUM-T1 | 211 [172, 263] | 0.00 (miss 0%) | 8.60 (miss 7%) | 3.17 (miss 2%) | 6.08 (miss 0%) |
| CUSUM-T2 | 229 [185, 287] | 89.50 (miss 78%) | 0.88 (miss 0%) | 0.80 (miss 0%) | 91.90 (miss 87%) |
| CUSUM-T3 (Spec) | 209 [170, 259] | 80.63 (miss 62%) | 38.78 (miss 32%) | 1.67 (miss 0%) | 90.58 (miss 82%) |
| OR(T1,T3) @a/2 | 279 [220, 360] | 3.60 (miss 0%) | 54.42 (miss 50%) | 5.87 (miss 2%) | 11.00 (miss 0%) |
| Tri-track @a/3 | 302 [236, 392] | 5.93 (miss 0%) | 1.22 (miss 0%) | 1.58 (miss 0%) | 12.78 (miss 0%) |
| Concat-z(T1+T3) | 196 [161, 242] | 0.00 (miss 0%) | 2.57 (miss 2%) | 0.35 (miss 0%) | 7.23 (miss 0%) |

### ARL0 target 1000

| method | measured ARL0 [Garwood 95%] | node_crash | link_degradation | partition | telemetry_drift |
|---|---|---|---|---|---|
| CUSUM-T1 | 1056 [668, 1781] | 9.85 (miss 0%) | 91.18 (miss 90%) | 77.72 (miss 73%) | 15.37 (miss 0%) |
| CUSUM-T2 | 1357 [809, 2482] | 98.23 (miss 97%) | 1.47 (miss 0%) | 2.12 (miss 0%) | 98.42 (miss 98%) |
| CUSUM-T3 (Spec) | 905 [592, 1462] | 100.00 (miss 100%) | 90.12 (miss 88%) | 42.43 (miss 33%) | 100.00 (miss 100%) |
| OR(T1,T3) @a/2 | 1267 [768, 2263] | 29.48 (miss 17%) | 93.00 (miss 92%) | 76.73 (miss 72%) | 17.35 (miss 0%) |
| Tri-track @a/3 | 1056 [668, 1781] | 44.45 (miss 32%) | 3.05 (miss 0%) | 3.92 (miss 0%) | 18.05 (miss 0%) |
| Concat-z(T1+T3) | 1056 [668, 1781] | 4.38 (miss 0%) | 85.53 (miss 83%) | 30.88 (miss 20%) | 18.72 (miss 0%) |
