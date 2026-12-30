# RobotDataGuard Correction — measured results

**Final protocol**

Real LeRobot numeric demonstrations, 50 episodes / 11,939 recorded frames. Synthetic constant action shifts; no closed-loop task evaluation.

| Train episodes | Shift | F1 | Applied shift MAE (frames)* | Exact recovery* | Within 1 frame* | Nominal false corrections | Label error before* | Label error after* |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 0.947 | 0.450 | 0.850 | 0.900 | 0.000 | 0.1453 | 0.0138 |
| 8 | 8 | 1.000 | 0.150 | 0.850 | 1.000 | 0.000 | 0.2825 | 0.0051 |
| 8 | 12 | 1.000 | 0.150 | 0.850 | 1.000 | 0.000 | 0.4072 | 0.0051 |
| 32 | 4 | 0.968 | 0.325 | 0.863 | 0.938 | 0.000 | 0.1440 | 0.0102 |
| 32 | 8 | 1.000 | 0.138 | 0.863 | 1.000 | 0.000 | 0.2786 | 0.0044 |
| 32 | 12 | 1.000 | 0.138 | 0.863 | 1.000 | 0.000 | 0.4004 | 0.0044 |

* Recovery and label errors are measured only on intentionally corrupted episodes. Nominal false corrections are computed on untouched episodes.

## Offline normalized action MAE (lower is better)

| Train episodes | Shift | persistence | clean | corrupted | filtered | random_matched | corrected_full | corrected_matched |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 0.1827 | 0.1123 | 0.1491 | 0.1449 | 0.1605 | 0.1153 | 0.1266 |
| 8 | 8 | 0.1827 | 0.1123 | 0.2224 | 0.1417 | 0.2239 | 0.1129 | 0.1348 |
| 8 | 12 | 0.1827 | 0.1123 | 0.3058 | 0.1418 | 0.3231 | 0.1129 | 0.1402 |
| 32 | 4 | 0.1827 | 0.0768 | 0.1141 | 0.0970 | 0.1312 | 0.0791 | 0.0947 |
| 32 | 8 | 0.1827 | 0.0768 | 0.1810 | 0.0930 | 0.1823 | 0.0770 | 0.0913 |
| 32 | 12 | 0.1827 | 0.0768 | 0.2527 | 0.0922 | 0.2775 | 0.0770 | 0.0943 |

## Paired differences (positive favors correction)

| Train episodes | Shift | Corrupted − corrected full | Filtered − corrected full | Random matched − corrected matched |
|---:|---:|---:|---:|---:|
| 8 | 4 | +0.0338 [+0.0241, +0.0427] | +0.0296 [+0.0170, +0.0422] | +0.0339 [+0.0270, +0.0394] |
| 8 | 8 | +0.1095 [+0.0831, +0.1309] | +0.0287 [+0.0166, +0.0404] | +0.0891 [+0.0652, +0.1112] |
| 8 | 12 | +0.1928 [+0.1565, +0.2191] | +0.0288 [+0.0171, +0.0418] | +0.1829 [+0.1625, +0.2039] |
| 32 | 4 | +0.0350 [+0.0324, +0.0377] | +0.0179 [+0.0168, +0.0193] | +0.0364 [+0.0322, +0.0407] |
| 32 | 8 | +0.1040 [+0.0990, +0.1095] | +0.0160 [+0.0142, +0.0179] | +0.0910 [+0.0696, +0.1124] |
| 32 | 12 | +0.1757 [+0.1644, +0.1880] | +0.0152 [+0.0128, +0.0176] | +0.1833 [+0.1567, +0.2099] |

Intervals are descriptive bootstrap intervals over overlapping matched split seeds. Positive differences favor correction; negative results must be reported. Full correction versus filtering also changes data quantity; matched correction versus matched random removal isolates the correction operation at equal examples.

![Prediction](prediction.png)

![Recovery](recovery.png)
