# Sweep results — ./sweeps/phase3

Generated: 2026-06-26T02:40:37+00:00

**Objective:** `combined`  **Trials:** 12  **Completed:** 12

| # | trial | best_ep | best_score | val acc_cls | val acc_det | AP | DLF recall | status |
|---|-------|---------|------------|-------------|-------------|-----|-----------|--------|
| 1 | `p3_11_e64_L3_onecycle_hybw2_bs32` | 54 | 0.958 | 0.948 | 1.000 | 1.000 | 0.000 | ok |
| 2 | `p3_09_e64_L3_plateau_pw0.2` | 46 | 0.948 | 0.935 | 1.000 | 1.000 | 0.000 | ok |
| 3 | `p3_07_e64_L4_onecycle_pw0.2` | 48 | 0.947 | 0.934 | 1.000 | 1.000 | 0.000 | ok |
| 4 | `p3_06_e80_L3_onecycle_pw0.2` | 51 | 0.946 | 0.933 | 1.000 | 1.000 | - | ok |
| 5 | `p3_04_e64_L3_onecycle_focal` | 52 | 0.946 | 0.932 | 1.000 | 1.000 | - | ok |
| 6 | `p3_10_e64_L3_fixlr_pw0.2` | 53 | 0.945 | 0.931 | 1.000 | 1.000 | - | ok |
| 7 | `p3_08_e64_L3_cosine_pw0.2` | 28 | 0.937 | 0.922 | 1.000 | 1.000 | - | ok |
| 8 | `p3_05_e64_L3_onecycle_focal_hybw2` | 1 | 0.425 | 0.425 | 0.425 | 0.375 | - | ok |
| 9 | `p3_00_e64_L3_onecycle_pw0.2` | - | - | - | - | 1.000 | - | ok |
| 10 | `p3_01_e64_L3_onecycle_lr2e-3_pw0.2` | - | - | - | - | 1.000 | - | ok |
| 11 | `p3_02_e64_L3_onecycle_hybw2` | - | - | - | - | 1.000 | - | ok |
| 12 | `p3_03_e64_L3_onecycle_hybw3` | - | - | - | - | 1.000 | - | ok |

## Per-class recall (top 5 by objective)

| trial | NOISE | VT | LF | DLF | HYBRID |
|-------|-------|-----|-----|-----|--------|
| `p3_11_e64_L3_onecycle_hybw2_bs32` | 1.000 | 0.986 | 0.905 | 0.903 | 0.777 |
| `p3_09_e64_L3_plateau_pw0.2` | 1.000 | 0.964 | 0.875 | 0.876 | 0.770 |
| `p3_07_e64_L4_onecycle_pw0.2` | 1.000 | 0.961 | 0.886 | 0.888 | 0.720 |
| `p3_06_e80_L3_onecycle_pw0.2` | 1.000 | 0.958 | 0.902 | 0.906 | 0.740 |
| `p3_04_e64_L3_onecycle_focal` | 1.000 | 0.978 | 0.881 | 0.888 | 0.764 |
