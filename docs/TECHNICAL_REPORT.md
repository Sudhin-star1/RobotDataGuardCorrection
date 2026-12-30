# Correct or Discard? Temporal Realignment of Robot Demonstrations Under Data Scarcity

**A controlled offline imitation-learning study**

Sudhin · Independent research · December 2026  
GitHub: [Sudhin-star1](https://github.com/Sudhin-star1)  
Independent technical report; not peer reviewed.

## Abstract

Temporally mismatched state–action pairs can compromise the usefulness of recorded robotic demonstrations. Discarding suspicious episodes is a practical remedy but can reduce training data availability. This study evaluates whether blind temporal action realignment can preserve useful demonstrations and improve offline behavior-cloning performance. We use 50 real SO-101 pick-and-place episodes (11,939 frames, 30 Hz) and inject constant signed action shifts of 4, 8 and 12 frames into half of each training set. A motion-correlation estimator calibrated on eight disjoint episodes identifies and reverses suspicious offsets. Seven comparison conditions are evaluated under five predetermined episode-level splits and nested training budgets of 8 and 32 episodes. Corrected-full training reduced mean held-out normalized action MAE relative to filtering by 16.5–20.4% across the six conditions, with positive differences in all 30 paired comparisons. At 8 episodes, the absolute average improvement was 0.02905, versus 0.01638 at 32 episodes (1.77×); this scarcity effect was not uniform across seeds. Detection F1 ranged from 0.947 to 1.000, exact applied-offset recovery from 85.0% to 86.25%, and observed nominal false corrections were zero. At identical selected training rows, correcting labels also improved prediction in all 30 paired comparisons. These results support temporal correction as a promising data-preservation strategy in this controlled setting, not as proof of closed-loop physical task success or naturally occurring fault recovery.

**Keywords:** robot learning from demonstration, data curation, temporal alignment, behavior cloning, offline evaluation, data scarcity.

## 1. Introduction

Robot learning from demonstration depends on informative state–action pairs. Physical actuator response and recording pipelines may introduce temporal offsets, motivating methods that distinguish expected behavior from suspicious alignment. Rejection of suspected data is a reasonable baseline, but can remove useful demonstrations. This study asks whether repairing the temporal labels is preferable under controlled corruption, especially when data are scarce.

Prior work on demonstration curation [2] and consistency metrics [3] motivates studying how training data quality influences learned policies. LeRobot provides time-indexed robot observations and actions [1,4]. We do not claim a new cross-correlation algorithm or compare against the full methods of those papers. The contribution is a small reproducible evaluation of a calibrated repair operation using nested data budgets and identical-row controls.

## 2. Research hypotheses

H1: corrected-full training yields lower held-out action prediction MAE than removing flagged demonstrations.  
H2: the absolute benefit of correction over filtering is greater at 8 episodes than at 32.  
H3: blind temporal realignment reduces applied residual shift and original-action label error.  
H4: correction improves prediction when the compared models receive exactly the same training examples, with only the recorded action labels changed.

The null expectation is no corresponding improvement. Negative outcomes are retained. The hypotheses were recorded before the pilot; the protocol was committed before the final run.

## 3. Dataset and experimental protocol

The data are from the public LeRobot SO-101 pick-and-place dataset [1], pinned to revision `f641879e22172be7e8161d5e6c1503c2d2feb657`. The numeric streams contain six state and six action components (shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper), at 30 Hz. Images are not used. The original recordings are treated as nominal, not independently certified correctly aligned.

| Parameter | Setting |
|---|---|
| Raw data | 50 unique episodes, 11,939 recorded frames |
| Calibration / training pool / test | 8 / 32 / 10 disjoint episodes within each split |
| Nested training budgets | First 8 of 32 / all 32 |
| Injected magnitude | 4, 8, 12 frames (approximately 133, 267, 400 ms) |
| Injected fraction | 50%, equally balanced positive and negative offsets |
| Seeds | 202601–202605 |
| Pilot | Seed 999, 8 training episodes, 8-frame shift; excluded from final results |

The same training and test episodes are used for all conditions within each split; corrupted IDs and signs are reused across severities, and the 8-demo group is nested within the 32-demo group. There are 30 seed/size/severity combinations, not 30 independent datasets. The audit records 600 episode-condition instances, including 300 intentionally corrupted instances. These are repeated measurements, not 600 distinct recordings.

### 3.1 Corruption model

Let A(t) denote the nominal recorded action label and S(t) the observed joint state. Artificial corruption produces B(t) = A(t+d), where d is a signed integer offset. The state is unchanged. All sequences first use a common 12-frame boundary crop; the shifted action labels are taken only from valid indices. There is no circular roll or padding.

### 3.2 Calibrated temporal correction

For each episode, estimate a lag k by maximizing the mean Pearson correlation between joint-position increments of S(t) and B(t+k), using a fixed interior support over k = −20,…,+20 frames and excluding non-varying components.

On the eight nominal calibration episodes, compute the median estimated lag c. The tolerance is max(3, ceil(Q90(|k−c|))+1) frames. Flag an episode when |k−c| exceeds that tolerance. The signed corruption estimate is d_hat = round(c−k). When flagged and |d_hat| ≤ 20, apply the opposite offset to the *observed* action stream. When a flag is outside the repair range, record abstention and leave the sequence unchanged. Unflagged episodes also remain unchanged.

The correction algorithm does not access original labels or known injected offsets. Those are retained exclusively for direct recovery evaluation and the nominal-clean control. All training and test conditions use an additional common 20-frame crop. This ensures that the repair is evaluated on valid overlapping support and the uncorrected control does not enjoy a different boundary treatment.

### 3.3 Learning model and comparison conditions

A residual multilayer perceptron (MLP) predicts recorded action minus current state. Inputs: six joint state components at times t, t−2, t−4 (18 inputs). Architecture: two hidden layers of 64 ReLU units, six outputs, Adam, 80 epochs, batch size 128, learning rate 0.001. Calibration action standard deviations scale targets and error metrics; input standardization uses only the corresponding condition's training rows.

| Condition | Data treatment |
|---|---|
| Persistence | Predict current joint state as action; no training |
| Clean | All original nominal training labels |
| Corrupted | Full training set including injected shifts |
| Filtered | Discard flagged episodes, then match the random control's row budget |
| Random matched | Randomly retain the same number of episodes as filtering and equalize row count |
| Corrected full | Realign flagged episodes; retain all rows |
| Corrected matched | Same episodes and exact row indices as random matched, with repaired labels |

Full corrupted, clean and full corrected use identical input rows. The matched comparison uses identical selected episode IDs and row indices, making it a direct test of the repair operation rather than sample count. Filtered and random matched also have equal episode and row counts. Full correction versus filtering is a practical data-preservation comparison, not an equal-volume comparison.

Five seeds × two training sizes give 10 clean MLP fits reused across severities. Five additional learned conditions per size/severity/split give 150 intervention fits, totaling 160 MLP fits. Persistence is evaluated without fitting.

## 4. Evaluation

Primary downstream outcome: normalized MAE on untouched held-out recorded actions, using calibration action standard deviations. Each held-out episode has equal weight within a seed; each seed has equal weight within a size/severity condition. Direct recovery is measured against the known injected shift and original nominal action labels. Detection precision, recall and F1 refer only to artificial corruption labels. Applied residual shift is |d + applied offset|. Exact and within-one-frame recovery are measured only on injected episodes; false correction is measured on nominal episodes.

Paired differences compare baseline error minus corrected error within each seed, positive favoring correction. Descriptive percentile bootstrap intervals use 10,000 resamples of the five matched seed effects, with 2.5th and 97.5th percentiles. These are conditional summaries of overlapping episode splits, not independent-population confidence intervals or formal significance tests. The scarcity contrast below is a descriptive post-run aggregation of the pre-run H2 comparison.

## 5. Results

Record counts were verified from the user's terminal: 600 audit records, 2,100 held-out episode metric records and 210 training summaries. The analyzer completed all integrity checks and produced the final summary. The pilot was not included. The seven manifest-listed source hashes match the distributed protocol source files.

### 5.1 Temporal detection and direct label recovery

| Demos | Shift | Precision | Recall | F1 | Exact recovery | Within 1 frame | Residual MAE (frames) | False correction | Label NMAE before → after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 1.000 | 0.900 | 0.947 | 0.850 | 0.900 | 0.450 | 0.000 | 0.1453 → 0.0138 |
| 8 | 8 | 1.000 | 1.000 | 1.000 | 0.850 | 1.000 | 0.150 | 0.000 | 0.2825 → 0.0051 |
| 8 | 12 | 1.000 | 1.000 | 1.000 | 0.850 | 1.000 | 0.150 | 0.000 | 0.4072 → 0.0051 |
| 32 | 4 | 1.000 | 0.938 | 0.968 | 0.863 | 0.938 | 0.325 | 0.000 | 0.1440 → 0.0102 |
| 32 | 8 | 1.000 | 1.000 | 1.000 | 0.863 | 1.000 | 0.138 | 0.000 | 0.2786 → 0.0044 |
| 32 | 12 | 1.000 | 1.000 | 1.000 | 0.863 | 1.000 | 0.138 | 0.000 | 0.4004 → 0.0044 |

At 8 and 12 frames, detection found all intentionally corrupted instances in the evaluated splits. At 4 frames, recall was lower (0.900 and 0.9375 for 8 and 32 demos, respectively), consistent with mild shifts falling inside the fixed tolerance. The estimated shift MAE was 0.150 frames for 8 demos and 0.1375 for 32 across magnitudes; applied residual MAE increased at 4 frames because some shifts were not acted on. No abstentions were observed. There were no observed false corrections on nominal recordings, but this does not establish a zero population false-positive rate.

Mean direct label error reductions across the six conditions range from 90.48% to 98.89%. Exact recovery remains imperfect (85.0–86.25%), underscoring the difference between detection and actual repair.

![Recovery results](../results/final/recovery.png)

### 5.2 Held-out action prediction

| Training demos | Shift (frames) | Persistence | Nominal clean | Corrupted | Filtered | Random matched | Corrected full | Corrected matched |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 0.1827 | 0.1123 | 0.1491 | 0.1449 | 0.1605 | 0.1153 | 0.1266 |
| 8 | 8 | 0.1827 | 0.1123 | 0.2224 | 0.1417 | 0.2239 | 0.1129 | 0.1348 |
| 8 | 12 | 0.1827 | 0.1123 | 0.3058 | 0.1418 | 0.3231 | 0.1129 | 0.1402 |
| 32 | 4 | 0.1827 | 0.0768 | 0.1141 | 0.0970 | 0.1312 | 0.0791 | 0.0947 |
| 32 | 8 | 0.1827 | 0.0768 | 0.1810 | 0.0930 | 0.1823 | 0.0770 | 0.0913 |
| 32 | 12 | 0.1827 | 0.0768 | 0.2527 | 0.0922 | 0.2775 | 0.0770 | 0.0943 |

![Prediction errors](../results/final/prediction.png)

Full correction achieved lower mean error than both corrupted and filtered training in every condition. All 30 individual paired seed/size/severity differences were positive for each of these comparisons. The maximum severe-shift reduction relative to full corrupted training was about 69.5% (32 demos, 12-frame shift). Corrected-full training remained slightly worse than the nominal-clean baseline in every aggregate condition, with relative gaps of approximately 0.3–3.0%. This is near-recovery of the original-data baseline, not superiority to clean data.

### 5.3 Paired comparisons

| Demos | Shift | Corrupted − corrected full | Filtered − corrected full | Random matched − corrected matched |
|---:|---:|---:|---:|---:|
| 8 | 4 | +0.0338 [+0.0241, +0.0427] | +0.0296 [+0.0170, +0.0422] | +0.0339 [+0.0270, +0.0394] |
| 8 | 8 | +0.1095 [+0.0831, +0.1309] | +0.0287 [+0.0166, +0.0404] | +0.0891 [+0.0652, +0.1112] |
| 8 | 12 | +0.1928 [+0.1565, +0.2191] | +0.0288 [+0.0171, +0.0418] | +0.1829 [+0.1625, +0.2039] |
| 32 | 4 | +0.0350 [+0.0324, +0.0377] | +0.0179 [+0.0168, +0.0193] | +0.0364 [+0.0322, +0.0407] |
| 32 | 8 | +0.1040 [+0.0990, +0.1095] | +0.0160 [+0.0142, +0.0179] | +0.0910 [+0.0696, +0.1124] |
| 32 | 12 | +0.1757 [+0.1644, +0.1880] | +0.0152 [+0.0128, +0.0176] | +0.1833 [+0.1567, +0.2099] |

Values are mean paired differences [descriptive 95% bootstrap intervals]. The matched random-minus-corrected contrast was positive in all 30 underlying comparisons. Since those pairs use the same selected episodes and rows, this supports a benefit from action-label correction rather than a larger dataset alone. Full correction versus filtering also benefits from preserving data, which is deliberately part of that comparison.

### 5.4 Data scarcity

| Training budget | Mean absolute filtering-minus-corrected-full difference over three severities | Relative improvement range |
|---|---:|---:|
| 8 demonstrations | 0.02905 | 20.29–20.43% |
| 32 demonstrations | 0.01638 | 16.51–18.48% |

The mean absolute improvement is 1.77× larger in the scarce condition. For matched seeds, averaging each seed's differences across the three severities, the 8-minus-32 effects are +0.01596, +0.01547, −0.00521, −0.00148 and +0.03863. Thus 3 of 5 seeds favor a larger scarcity benefit, while 2 do not. H2 receives descriptive support, but the effect is heterogeneous and should not be described as a universal rule or a definitive statistical interaction.

## 6. Discussion

H1, H3 and H4 are supported within the evaluated protocol. The practical correction-versus-filtering comparison is positive throughout, applied-offset and label errors are reduced, and matched-row comparisons favor correction even after controlling data identity and quantity. H2 is supported at aggregate level only, with seed variability as noted above.

A small shift can be harder to distinguish from natural lag than a larger shift. This offers an explanation for the lower recall at four frames. In the pilot, one episode was shifted by +8 frames but estimated at +7; its label error decreased from 0.215964 to 0.028798 despite a one-frame residual. A plausible cause is episode-dependent intrinsic lag, but the causal explanation was not independently established. The case was not used to tune the final method.

The protocol shows a possible way to salvage data rather than discard entire demonstration episodes. A production curation pipeline could use a versioned audit, conservative repair, review or abstention, and downstream evaluation. The current project does not establish that such a pipeline improves an industrial deployed model.

## 7. Limitations and future work

- One recorded robot, one pick-and-place task, limited episodes and overlapping data splits.
- Constant artificial action-label shifts, not measured naturally occurring corruption, clock drift, missing frames or nonuniform timing jitter.
- Natural actuator delay and task-dependent motion can confound lag estimates; nominal labels are not independently certified as ground truth physical alignment.
- Offline state-only MLP; no camera input, task language, VLA model, simulation rollout, or real-robot closed-loop test.
- No measured robot task success, safety, deployment throughput or cost savings. No claim of state-of-the-art novelty.
- The fixed detector threshold can miss mild shifts. A future study could evaluate confidence-aware correction, time-varying misalignment, multiple datasets and robots, and closed-loop policy success using independent test conditions.

## 8. Reproducibility and availability

Frozen protocol commit: `6278683`. The user reported nine passing unit tests and final record counts. The run was performed on a Linux x86-64 laptop with Python 3.12.3, NumPy 2.3.5, Pandas 2.2.3, PyArrow 25.0.1 and scikit-learn 1.8.0.

Dataset revision and SHA-256 hashes are pinned in `results/final/manifest.json`. The raw dataset is obtained from its original public repository, not redistributed. The GitHub release should include code, pre-run hypothesis, manifest, audit, held-out metrics, training summaries, split metadata, results tables and figures.

```bash
python fetch_data.py
python -m unittest -v
python correction.py --out results/reproduction
python correction_analyze.py results/reproduction
```

See the [README](../README.md) for environment setup. Use a fresh output directory; do not overwrite archived evidence.

## 9. Conclusion

Blind temporal repair improved offline action regression compared with both discarding suspected demonstrations and matched uncorrected training examples in this controlled study. The results provide a reproducible demonstration of the potential value of temporal data correction, including under scarce training conditions. The evidence remains restricted to synthetic corruption on real numeric recordings and does not establish physical task success. Broader datasets and closed-loop evaluation are necessary before making production claims.

## References

1. LeRobot. [SO-101 pick-and-place dataset](https://huggingface.co/datasets/lerobot/svla_so101_pickplace). Pinned revision above.
2. [Quality over Quantity: Demonstration Curation via Influence Functions for Data-Centric Robot Learning](https://arxiv.org/abs/2603.09056), 2026.
3. [Consistency Matters: Defining Demonstration Data Quality Metrics in Robot Learning from Demonstration](https://arxiv.org/abs/2412.14309), 2024 preprint.
4. Hugging Face. [LeRobotDataset v3.0 documentation](https://huggingface.co/docs/lerobot/lerobot-dataset-v3).

## Contribution and AI assistance

Sudhin formulated the research questions with guidance, recorded a pre-run hypothesis, verified and executed the pilot and final correction protocols on his laptop, and obtained the reported evidence. ChatGPT assisted with protocol design, implementation and drafting, and summarized the user-provided outputs; it did not run the correction pilot or final experiment. This technical report should be reviewed by the author before publication.
