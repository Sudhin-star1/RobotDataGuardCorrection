# RobotDataGuard Correction
**Correct or discard? Temporal realignment of robot demonstrations under data scarcity**

A reproducible, CPU-only study of whether repairing temporally misaligned robot demonstrations is more useful than discarding them. Uses real recorded SO-101 pick-and-place joint-state/action data, with controlled synthetic action-label shifts.

**Status:** completed independent experimental study (December 2026); not peer reviewed. No physical deployment or robot safety claim.

## Key results

- 50 recorded episodes, 11,939 frames at 30 Hz.
- Five predetermined split seeds, two training sizes (8 and 32), three injected shift magnitudes (4, 8, 12 frames), seven comparison conditions.
- 160 neural network fits (10 clean fits reused across severities and 150 intervention fits); persistence is non-learned.
- **Corrected-full training outperformed filtering in all 30 paired seed/size/severity comparisons**, reducing mean held-out normalized action MAE by 16.5–20.4% across the six aggregated conditions.
- Mean absolute improvement over filtering: 0.02905 with 8 demos vs 0.01638 with 32 (1.77×). This scarcity pattern held for 3 of 5 seed-level averages, not every seed.
- Detection F1 0.947–1.000; exact applied-shift recovery 85.0–86.25%; zero observed false corrections on nominal episodes.
- Correction brought the mean error within 0.3–3.0% of nominal-clean training across conditions.

### Held-out normalized action MAE (lower is better)

| Training demos | Shift (frames) | Persistence | Nominal clean | Corrupted | Filtered | Random matched | Corrected full | Corrected matched |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 0.1827 | 0.1123 | 0.1491 | 0.1449 | 0.1605 | 0.1153 | 0.1266 |
| 8 | 8 | 0.1827 | 0.1123 | 0.2224 | 0.1417 | 0.2239 | 0.1129 | 0.1348 |
| 8 | 12 | 0.1827 | 0.1123 | 0.3058 | 0.1418 | 0.3231 | 0.1129 | 0.1402 |
| 32 | 4 | 0.1827 | 0.0768 | 0.1141 | 0.0970 | 0.1312 | 0.0791 | 0.0947 |
| 32 | 8 | 0.1827 | 0.0768 | 0.1810 | 0.0930 | 0.1823 | 0.0770 | 0.0913 |
| 32 | 12 | 0.1827 | 0.0768 | 0.2527 | 0.0922 | 0.2775 | 0.0770 | 0.0943 |

![Prediction error by training size and corruption severity](results/final/prediction.png)

![Temporal recovery and false correction rates](results/final/recovery.png)

## How it works

1. Validate a pinned public dataset and split **whole episodes**: 8 trusted calibration, 32 candidate training, 10 held-out test.
2. Form nested training groups of 8 and 32. Inject balanced signed constant action shifts into half of each training set.
3. Estimate natural state/action lag using calibrated joint-motion cross-correlation; flag suspicious episodes using a fixed tolerance.
4. Realign flagged action sequences using the opposite estimated shift, without inspecting injected labels. Use a common crop to avoid wraparound and padding.
5. Train the same residual MLP under seven data conditions, including filtering, full correction, and correction on exactly the same rows as a random-removal baseline.
6. Evaluate untouched held-out action labels; separately assess direct recovery using known synthetic offsets.

The full correction versus corrupted comparison keeps all training rows. The matched correction versus random-removal comparison keeps precisely the same episode and row indices. The comparison against filtering deliberately allows correction to retain more data.

## Reproduce

Python 3.12; CPU only. No ROS, Gazebo, GPU or physical robot required. The original numeric dataset is fetched from its public source; raw data are not included in this repository.

```bash
python3 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH
python -m pip install -r requirements.txt
python fetch_data.py
python experiment.py --inspect --out unused
python -m unittest -v
python -m py_compile correction.py correction_analyze.py test_correction.py
```

Optional smoke test (separate pilot seed; not final evidence):

```bash
python correction.py --pilot --out results/pilot_reproduction
python correction_analyze.py results/pilot_reproduction
```

Reproduce the frozen final protocol in a **new output directory**; the scripts will not overwrite the published run:

```bash
python correction.py --out results/reproduction
python correction_analyze.py results/reproduction
cat results/reproduction/RESULTS.md
```

Frozen experimental source commit: `6278683`. The run manifest records source and dataset SHA-256 hashes, dependencies and seeds.

## Repository layout

| File | Purpose |
|---|---|
| `fetch_data.py` | Fetch numeric recordings and metadata |
| `experiment.py` | Dataset integrity, shared signal processing and MLP helpers |
| `correction.py` | Blind temporal correction and controlled experiment |
| `correction_analyze.py` | Integrity checks, metrics, paired comparisons and plots |
| `analyze.py` | Shared bootstrap helper / original filtering analysis |
| `test_correction.py`, `test_robotdataguard.py` | Nine unit tests |
| `docs/HYPOTHESIS.md` | Pre-run hypotheses |
| `docs/TECHNICAL_REPORT.md` | Complete technical report |

## Evidence

- [Technical report](docs/TECHNICAL_REPORT.md)
- [Measured results](results/final/RESULTS.md)
- [Summary JSON](results/final/summary.json)
- [Manifest](results/final/manifest.json)
- [Audit](results/final/audit.csv) (600 records)
- [Held-out metrics](results/final/test_metrics.csv) (2,100 records)
- [Training summaries](results/final/training.csv) (210 records)
- [Splits](results/final/splits.json), [per-seed metrics](results/final/per_seed.csv)

## Limitations

The original recordings are treated as nominal, not independently certified aligned. Injected shifts are constant within each episode. Intrinsic actuator lag can be confused with recording misalignment. The small, single-task dataset and overlapping splits limit generalization; bootstrap intervals are descriptive, not independent-population inference. The neural predictor is state-only, not a visual-language-action model. Offline MAE does not establish closed-loop task success, safety, or performance on naturally corrupted data.

Dataset: [LeRobot SO-101 pick-and-place](https://huggingface.co/datasets/lerobot/svla_so101_pickplace), Apache-2.0, revision `f641879e22172be7e8161d5e6c1503c2d2feb657`.

### Related work

- [Quality over Quantity: Demonstration Curation via Influence Functions for Data-Centric Robot Learning](https://arxiv.org/abs/2603.09056) (2026).
- [Consistency Matters: Defining Demonstration Data Quality Metrics in Robot Learning from Demonstration](https://arxiv.org/abs/2412.14309) (2024 preprint).
- [LeRobotDataset v3.0 documentation](https://huggingface.co/docs/lerobot/lerobot-dataset-v3).

### Attribution

Experiments were executed by Sudhin (GitHub: [Sudhin-star1](https://github.com/Sudhin-star1)) on a local Ubuntu laptop. ChatGPT assisted with implementation, protocol design, analysis of the reported outputs and document drafting. The correction pilot and final experiments were not executed by the assistant.
