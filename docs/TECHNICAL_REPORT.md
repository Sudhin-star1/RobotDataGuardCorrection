# Correct or Discard? Temporal Realignment of Robot Demonstrations Under Data Scarcity
## A controlled offline imitation-learning study

Author: [Your name and affiliation]  
December 2026 · Independent technical report; not peer reviewed.

## Abstract
Temporal misalignment can contaminate demonstration data used for robot learning. We investigate whether blind episode-level action realignment preserves useful data compared with discarding suspected demonstrations, including in a small-data regime. The study uses 50 recorded robot pick-and-place episodes from the pinned LeRobot dataset and imposes controlled constant action shifts. Seven conditions evaluate a small residual MLP under matched episode splits, explicit clean and corrupted controls, and matched-row correction controls. [Insert actual results after running the frozen protocol.]

## Research questions
1. How accurately can the signed temporal offset be recovered using observed state/action increments and independent calibration?
2. Does correction improve held-out offline action prediction over corrupted full data and the matched random-removal control?
3. Does keeping corrected data yield lower error than dropping flagged demonstrations, especially with only 8 training episodes versus 32?
4. What failure modes remain, including nominal false corrections and imperfect recovery?

## Data and protocol
LeRobot `lerobot/svla_so101_pickplace`, revision `f641879e22172be7e8161d5e6c1503c2d2feb657`, 50 episodes, 11,939 frames, 30 Hz, six joint state/action components. Numeric streams only. Five predetermined split seeds yield 8 calibration, 32 candidate training, 10 test episodes. The first 8 training episodes form the nested scarce set. Half of each training set receives signed ±4, ±8, or ±12-frame shifts, equally balanced signs. Calibration and test are never corrupted; original recorded data are nominal, not independently certified aligned.

## Blind correction
For observed action stream B[t] = A[t+d], estimate the motion alignment lag by maximizing average joint increment Pearson correlation over −20..20 frames with equal interior support. Relative to calibration median lag c, estimate d_hat = round(c−lag). Flag if |lag−c| exceeds the larger of 3 frames or ceil(calibration 90th-percentile absolute deviation)+1. Apply offset −d_hat to the observed action stream if flagged and within ±20 frames; otherwise leave unchanged, recording abstention when outside range. All arms use identical initial 12-frame and further 20-frame central crops. No wraparound, padding, test labels, or nominal original labels are used by the detector or correction. Known injected offsets and originals are reserved for evaluation and the explicit clean baseline. Whole-episode correction does not represent time-varying drift repair.

## Comparisons
Residual MLP: current joint position and positions 2 and 4 frames earlier; two 64-unit ReLU hidden layers, Adam, 80 epochs, batch 128. Predict recorded action minus current state; fixed calibration action scaling, training-only input standardization. Seven conditions: persistence, clean, corrupted, filtered (remove flagged), random matched, corrected full, corrected matched. Clean/corrupted/corrected full use the same central examples; matched random/corrected matched use identical selected episodes and exact row indices. Filtered uses equal row/episode counts to matched controls. Full correction retains all episodes including unresolved cases.

## Metrics
Primary practical contrast: filtered MAE minus corrected-full MAE, especially at 8 episodes. Positive favors correction. Also compare corrupted minus corrected-full and matched random minus corrected-matched, which control row count and identity. Downstream error is normalized MAE over six joint actions, averaged equally across test episodes and then split seeds. Report detection precision/recall/F1, estimated signed shift absolute error, residual shift error after applied correction, exact recovery, within-one-frame rate, false corrections on nominal episodes, abstentions, and normalized label error before/after compared to nominal actions of intentionally corrupted episodes. Descriptive paired bootstrap intervals use five overlapping split seeds; no population inference.

## Results
[Awaiting independent final-run results. Do not insert simulated or expected numbers.]

## Limitations
This is an artificial constant-shift intervention using real recordings, not evidence of naturally occurring corruption or an automatic guarantee of alignment. Natural actuation latency, different motion profiles and uncertain nominal timestamps can confound the estimator. The MLP does not use video, language or closed-loop feedback. A favorable offline result does not establish physical task success. One dataset, robot and task, five overlapping splits; no novelty or safety certification claim.

## References
- [LeRobot SO-101 pick-place dataset](https://huggingface.co/datasets/lerobot/svla_so101_pickplace)
- [Quality over Quantity: Demonstration Curation via Influence Functions for Data-Centric Robot Learning](https://arxiv.org/abs/2603.09056)
- [Consistency Matters: Defining Demonstration Data Quality Metrics in Robot Learning from Demonstration](https://arxiv.org/abs/2412.14309)
