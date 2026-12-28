# End-to-end per-step latency of the hybrid detector

CPU: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs, one thread; Python 3.13.18, numpy 2.5.3, scipy 1.18.1, gudhi 3.13.0.

detector thresholds are set unreachably high so that every step runs the full update; the attribution is triggered at random (0.1 % of steps) to include its confirmation window cost; graph generation by the simulator is excluded.

| M0 | steps | T1 median | T2 (PH H0+H1) median | T2 (H0 only) median | T3 median | detector median | attribution median | total median | total p95 | total p99 | total max | peak Python MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 500 | 0.079 | 0.63 | 0.57 | 0.16 | 0.163 | 0.020 | 1.07 | 1.15 | 1.27 | 1.42 | 0.4 |
| 64 | 500 | 0.085 | 1.79 | 1.52 | 0.30 | 0.164 | 0.022 | 2.38 | 2.55 | 2.66 | 2.92 | 0.5 |
| 128 | 500 | 0.081 | 5.00 | 4.02 | 0.70 | 0.148 | 0.024 | 5.95 | 7.38 | 7.51 | 7.92 | 0.8 |
| 256 | 200 | 0.131 | 47.50 | 17.32 | 3.25 | 0.192 | 0.039 | 51.13 | 70.43 | 79.23 | 89.22 | 2.0 |
| 512 | 100 | 0.244 | 248.48 | 84.32 | 16.16 | 0.232 | 0.044 | 265.62 | 387.58 | 417.62 | 437.47 | 7.3 |
