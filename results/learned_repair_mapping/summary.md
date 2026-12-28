# Closed loop with a repair mapping learned on separate episodes

Oracle mode per true regime (tuning episodes): {'S2_churn': 'aggressive', 'S3_link_degradation': 'conservative', 'S4_cascading': 'conservative', 'S5_reconfig': 'aggressive', 'S6_compound_churn_link': 'conservative', 'S7_isodensity_rewiring': 'conservative', 'S8_telemetry_drift': 'nominal'}

## Learned mapping (bucket -> mode; tuning SLA per mode)

- Hybrid|S1_nominal|1000: node -> conservative (n=179, nominal 0.692, conservative 0.395, aggressive 0.485); link -> conservative (n=61, nominal 0.911, conservative 0.285, aggressive 0.951); reconfig -> aggressive (n=105, nominal 0.432, conservative 0.241, aggressive 0.174); telemetry -> conservative (n=66, nominal 0.942, conservative 0.927, aggressive 0.932)
- Tri-track OR|S1_nominal|1000: node -> conservative (n=180, nominal 0.692, conservative 0.395, aggressive 0.485); link -> conservative (n=60, nominal 0.914, conservative 0.278, aggressive 0.963); reconfig -> aggressive (n=60, nominal 0.350, conservative 0.181, aggressive 0.040); telemetry -> nominal (n=60, nominal 0.982, conservative 0.986, aggressive 0.989)
- MEWMA|S1_nominal|1000: node -> conservative (n=180, nominal 0.692, conservative 0.395, aggressive 0.485); link -> conservative (n=60, nominal 0.914, conservative 0.293, aggressive 0.947); reconfig -> aggressive (n=106, nominal 0.435, conservative 0.247, aggressive 0.185); telemetry -> conservative (n=66, nominal 0.939, conservative 0.926, aggressive 0.928)
- Hybrid|S1_nominal|10000: node -> conservative (n=180, nominal 0.692, conservative 0.396, aggressive 0.485); link -> conservative (n=60, nominal 0.914, conservative 0.290, aggressive 0.951); reconfig -> aggressive (n=87, nominal 0.410, conservative 0.230, aggressive 0.143); telemetry -> nominal (n=60, nominal 0.982, conservative 0.986, aggressive 0.988)
- Tri-track OR|S1_nominal|10000: node -> conservative (n=180, nominal 0.692, conservative 0.396, aggressive 0.485); link -> conservative (n=60, nominal 0.914, conservative 0.286, aggressive 0.955); reconfig -> aggressive (n=60, nominal 0.350, conservative 0.182, aggressive 0.042); telemetry -> nominal (n=60, nominal 0.982, conservative 0.986, aggressive 0.988)
- MEWMA|S1_nominal|10000: node -> conservative (n=180, nominal 0.692, conservative 0.396, aggressive 0.485); link -> conservative (n=60, nominal 0.914, conservative 0.300, aggressive 0.939); reconfig -> aggressive (n=85, nominal 0.416, conservative 0.243, aggressive 0.167); telemetry -> nominal (n=60, nominal 0.982, conservative 0.985, aggressive 0.986)
- Hybrid|S2_churn|1000: link -> conservative (n=57, nominal 0.983, conservative 0.317, aggressive 0.987); reconfig -> conservative (n=3, nominal 0.973, conservative 0.291, aggressive 0.993)
- Tri-track OR|S2_churn|1000: link -> conservative (n=54, nominal 0.987, conservative 0.325, aggressive 0.987); reconfig -> conservative (n=6, nominal 0.992, conservative 0.325, aggressive 0.992)
- MEWMA|S2_churn|1000: link -> conservative (n=55, nominal 0.983, conservative 0.317, aggressive 0.987); reconfig -> conservative (n=5, nominal 0.978, conservative 0.304, aggressive 0.991)
- Hybrid|S2_churn|10000: link -> conservative (n=51, nominal 0.987, conservative 0.326, aggressive 0.988); reconfig -> conservative (n=9, nominal 0.984, conservative 0.317, aggressive 0.988)
- Tri-track OR|S2_churn|10000: reconfig -> conservative (n=43, nominal 0.987, conservative 0.340, aggressive 0.987); link -> conservative (n=16, nominal 0.989, conservative 0.331, aggressive 0.989)
- MEWMA|S2_churn|10000: link -> conservative (n=53, nominal 0.987, conservative 0.325, aggressive 0.988); reconfig -> conservative (n=7, nominal 0.988, conservative 0.327, aggressive 0.989)

## ARL0 target 1000 — SLA violations after the change (strongest scalar: Scalar-conservative (Hybrid alarms))

| Transition | Hybrid + diagnosis (learned mapping) | Hybrid + diagnosis (paper mapping) | Tri-track OR + diagnosis (learned mapping) | MEWMA + diagnosis (learned mapping) | Scalar-conservative (Hybrid alarms) | Scalar-aggressive (Hybrid alarms) | Scalar-conservative (CUSUM-T3 alarms) | Scalar-aggressive (CUSUM-T3 alarms) | Hybrid alarms + oracle diagnosis | Static | Full oracle (best mode on tuning) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1->S2 | 0.347 | 0.312 | 0.348 | 0.347 | 0.348 | 0.312 | 0.352 | 0.319 | 0.312 | 0.603 | 0.310 |
| S1->S3 | 0.320 | 0.320 | 0.280 | 0.330 | 0.307 | 0.959 | 0.291 | 0.958 | 0.281 | 0.913 | 0.267 |
| S1->S4 | 0.420 | 0.503 | 0.416 | 0.421 | 0.418 | 0.504 | 0.424 | 0.511 | 0.414 | 0.711 | 0.413 |
| S1->S5 | 0.047 | 0.047 | 0.041 | 0.064 | 0.183 | 0.042 | 0.186 | 0.048 | 0.042 | 0.352 | 0.039 |
| S1->S6 | 0.430 | 0.641 | 0.427 | 0.431 | 0.426 | 0.641 | 0.433 | 0.636 | 0.426 | 0.763 | 0.424 |
| S1->S7 | 0.382 | 0.382 | 0.547 | 0.377 | 0.355 | 0.385 | 0.536 | 0.539 | 0.351 | 0.548 | 0.293 |
| S1->S8 | 0.986 | 0.986 | 0.982 | 0.986 | 0.986 | 0.989 | 0.982 | 0.982 | 0.982 | 0.982 | 0.982 |
| S2->S3 | 0.393 | 0.460 | 0.325 | 0.407 | 0.381 | 0.988 | 0.320 | 0.988 | 0.317 | 0.988 | 0.281 |
| mean | 0.416 | 0.457 | 0.421 | 0.420 | 0.425 | 0.603 | 0.441 | 0.623 | 0.391 | - | - |

Hybrid + diagnosis (learned mapping) minus strongest scalar:

- S1->S2: -0.000 [-0.001; +0.001], Holm p = 0.753
- S1->S3: +0.013 [+0.006; +0.021], Holm p = 0.00589
- S1->S4: +0.002 [+0.001; +0.005], Holm p = 0.0352
- S1->S5: -0.136 [-0.139; -0.131], Holm p = 1.46e-33
- S1->S6: +0.005 [+0.001; +0.009], Holm p = 0.136
- S1->S7: +0.027 [+0.025; +0.030], Holm p = 5.74e-28
- S1->S8: +0.000 [+0.000; +0.000], Holm p = 0.025
- S2->S3: +0.012 [+0.003; +0.023], Holm p = 0.025

Incident indicators (mean over transitions): wrong first repair, unresolved, time to the right mode

- Hybrid + diagnosis (learned mapping): 34 %, 25 %, 54.1 steps
- Hybrid + diagnosis (paper mapping): 47 %, 39 %, 81.6 steps
- Tri-track OR + diagnosis (learned mapping): 13 %, 25 %, 53.4 steps
- MEWMA + diagnosis (learned mapping): 34 %, 26 %, 56.1 steps
- Scalar-conservative (Hybrid alarms): 36 %, 27 %, 58.7 steps
- Scalar-aggressive (Hybrid alarms): 70 %, 63 %, 125.9 steps
- Scalar-conservative (CUSUM-T3 alarms): 26 %, 37 %, 77.3 steps
- Scalar-aggressive (CUSUM-T3 alarms): 52 %, 62 %, 126.0 steps
- Hybrid alarms + oracle diagnosis: 0 %, 2 %, 9.2 steps

## ARL0 target 10000 — SLA violations after the change (strongest scalar: Scalar-conservative (Hybrid alarms))

| Transition | Hybrid + diagnosis (learned mapping) | Hybrid + diagnosis (paper mapping) | Tri-track OR + diagnosis (learned mapping) | MEWMA + diagnosis (learned mapping) | Scalar-conservative (Hybrid alarms) | Scalar-aggressive (Hybrid alarms) | Scalar-conservative (CUSUM-T3 alarms) | Scalar-aggressive (CUSUM-T3 alarms) | Hybrid alarms + oracle diagnosis | Static | Full oracle (best mode on tuning) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1->S2 | 0.349 | 0.313 | 0.349 | 0.349 | 0.348 | 0.313 | 0.359 | 0.328 | 0.313 | 0.603 | 0.310 |
| S1->S3 | 0.299 | 0.299 | 0.284 | 0.308 | 0.293 | 0.950 | 0.295 | 0.942 | 0.288 | 0.913 | 0.267 |
| S1->S4 | 0.416 | 0.503 | 0.415 | 0.416 | 0.415 | 0.503 | 0.421 | 0.509 | 0.415 | 0.711 | 0.413 |
| S1->S5 | 0.047 | 0.047 | 0.042 | 0.085 | 0.184 | 0.044 | 0.245 | 0.155 | 0.044 | 0.352 | 0.039 |
| S1->S6 | 0.427 | 0.640 | 0.428 | 0.427 | 0.427 | 0.640 | 0.441 | 0.635 | 0.427 | 0.763 | 0.424 |
| S1->S7 | 0.471 | 0.471 | 0.548 | 0.470 | 0.456 | 0.471 | 0.548 | 0.548 | 0.456 | 0.548 | 0.293 |
| S1->S8 | 0.982 | 0.986 | 0.982 | 0.982 | 0.986 | 0.989 | 0.982 | 0.982 | 0.982 | 0.982 | 0.982 |
| S2->S3 | 0.330 | 0.429 | 0.363 | 0.335 | 0.330 | 0.988 | 0.335 | 0.988 | 0.326 | 0.988 | 0.281 |
| mean | 0.415 | 0.461 | 0.426 | 0.422 | 0.430 | 0.612 | 0.453 | 0.636 | 0.406 | - | - |

Hybrid + diagnosis (learned mapping) minus strongest scalar:

- S1->S2: +0.001 [-0.001; +0.004], Holm p = 0.655
- S1->S3: +0.006 [+0.000; +0.014], Holm p = 0.326
- S1->S4: +0.000 [+0.000; +0.001], Holm p = 0.635
- S1->S5: -0.137 [-0.140; -0.132], Holm p = 9.56e-34
- S1->S6: +0.000 [+0.000; +0.000], Holm p = -
- S1->S7: +0.015 [+0.012; +0.018], Holm p = 2.18e-15
- S1->S8: -0.004 [-0.004; -0.003], Holm p = 2.89e-32
- S2->S3: +0.000 [+0.000; +0.000], Holm p = -

Incident indicators (mean over transitions): wrong first repair, unresolved, time to the right mode

- Hybrid + diagnosis (learned mapping): 18 %, 25 %, 54.6 steps
- Hybrid + diagnosis (paper mapping): 45 %, 40 %, 83.3 steps
- Tri-track OR + diagnosis (learned mapping): 13 %, 26 %, 55.3 steps
- MEWMA + diagnosis (learned mapping): 18 %, 26 %, 58.6 steps
- Scalar-conservative (Hybrid alarms): 37 %, 32 %, 70.1 steps
- Scalar-aggressive (Hybrid alarms): 68 %, 63 %, 125.7 steps
- Scalar-conservative (CUSUM-T3 alarms): 21 %, 38 %, 81.6 steps
- Scalar-aggressive (CUSUM-T3 alarms): 50 %, 66 %, 135.5 steps
- Hybrid alarms + oracle diagnosis: 0 %, 7 %, 20.6 steps
