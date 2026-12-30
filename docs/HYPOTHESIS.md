# Research Hypothesis

## Primary Hypothesis (H1)
Automatically correcting temporally corrupted robotic
demonstrations will produce lower action prediction error
than discarding corrupted demonstrations.

## Data Scarcity Hypothesis (H2)
The benefit of correction over filtering will be greater
when training with 8 demonstrations than with 32
demonstrations, because discarding scarce data may remove
valuable learning information.

## Temporal Recovery Hypothesis (H3)
Cross-correlation-based temporal correction will reduce
the residual alignment error in corrupted demonstrations.

## Controlled Comparison (H4)
Corrected training data will produce lower prediction
error than uncorrected data when both models receive
exactly the same training examples.

## Null Hypothesis (H0)
Temporal correction provides no improvement over the
corresponding baseline methods.

## Evaluation Metrics
- Normalized Mean Absolute Error (MAE)
- Temporal shift recovery accuracy
- Residual temporal alignment error
- False correction rate on nominal demonstrations

All hypotheses will be evaluated using measured results,
including results that contradict our expectations.
