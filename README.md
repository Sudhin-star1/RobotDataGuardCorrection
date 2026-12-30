# RobotDataGuard — Temporal Correction
**Can blind temporal realignment salvage misaligned demonstrations rather than discard them?**

This extension compares correction against filtering for offline robot imitation learning on actual recorded SO-101 demonstrations. No results are supplied; run the protocol yourself. It is a controlled synthetic-corruption study, not a physical deployment or VLA evaluation.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py
python experiment.py --inspect --out unused
python -m unittest -v
python -m py_compile correction.py correction_analyze.py
```
The loader validates the pinned LeRobot dataset hashes. The old baseline scripts are included as reusable helpers; do not run the old baseline by mistake.

## Pilot and freeze
```bash
python correction.py --pilot --out results/pilot
python correction_analyze.py results/pilot
cat results/pilot/RESULTS.md
git init -b main
git add fetch_data.py experiment.py analyze.py correction.py correction_analyze.py test_robotdataguard.py test_correction.py requirements.txt README.md docs .gitignore
git commit -m "Freeze RobotDataGuard correction protocol"
git rev-parse HEAD
```
Pilot: seed 999, 8 training demos, 8-frame shift. Fix genuine bugs only and document changes before freezing. Do not tune based on final results.

## Final run
```bash
python correction.py --out results/final
python correction_analyze.py results/final
cat results/final/RESULTS.md
```
Expected: 5 split seeds × 2 training sizes × 3 shifts = 30 combinations; seven conditions (including persistence), 2,100 held-out episode metric rows, 600 training-episode audit rows, 210 training-summary rows. The clean MLP is reused across shifts (10 clean fits plus 150 intervention fits, 160 total). CPU time depends on your machine.

## Method
Each seed partitions 50 episodes into 8 trusted calibration, 32 candidate training, 10 untouched test. The scarce size 8 is nested inside the full size 32. Exactly half of each training set receives balanced signed shifts of 4, 8 or 12 frames; same corrupted IDs across severities. The repair estimates lag from observed joint increments and calibration only. If an episode is flagged, reverse the estimated shift; abstain if beyond the predefined ±20 frame repair range. All arms use the same central crop. No wrap or padding; no original clean labels enter the correction algorithm. Clean labels are used only for the explicit clean control and evaluating artificial corruption recovery.

Seven conditions: persistence, nominal-clean full training, corrupted full training, filtered (discard flagged), random-matched removal, corrected full, corrected matched. Full correction vs full corrupted changes only action labels; corrected matched vs random matched uses the exact same row indices and episode IDs. Filtered vs corrected full tests the practical tradeoff of data retention, not a pure equal-data comparison.

The primary downstream contrast is corrected full vs filtering, particularly at 8 training episodes. Report all three paired contrasts at both sizes and all severities; report direct shift recovery, nominal false corrections, and original-action error before/after.

## Evidence
- [Results](results/final/RESULTS.md)
- [Summary](results/final/summary.json)
- [Audit](results/final/audit.csv)
- [Metrics](results/final/test_metrics.csv)
- [Training](results/final/training.csv)
- [Splits](results/final/splits.json)
- [Manifest](results/final/manifest.json)
- [Technical report](docs/TECHNICAL_REPORT.md)

Dataset: [LeRobot SO-101 pick-place](https://huggingface.co/datasets/lerobot/svla_so101_pickplace), pinned revision f641879e22172be7e8161d5e6c1503c2d2feb657, Apache-2.0. Raw recordings are downloaded, not redistributed.

Limitations: artificial uniform shifts, single task and robot, actuator lag can be confounded with recording misalignment, offline joint-only MLP, nominal data not independently certified clean. Overlapping episode splits yield descriptive, not population, bootstrap intervals. No claim of improved real robot task success, novelty or peer-reviewed acceptance.
