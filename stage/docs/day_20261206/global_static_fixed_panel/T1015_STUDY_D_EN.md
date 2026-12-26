# Study D. Does supervising the clearance difference improve action ranking?

## Objective and comparison

In Study C, the original person-specific estimator sometimes identified the limiting pedestrian for both actions but reversed their ranking. We evaluated a single modification to the training loss. Both estimators used the same 21 inputs, training-set standardization, clipping at four standard deviations and a quadratic expansion with 253 columns including the intercept. The four outputs were front and rear clearances for smaller and larger drive.

For each training start, h selects the measured limiting pedestrian for smaller drive with weight +1 and for larger drive with weight −1. Ties select the front pedestrian. With y the four measured clearances, p the predictions, d = hᵀy and t = hᵀp, the additional loss was (t − d)² + I(|Δ| ≥ 0.01) max(0, 0.001 − sign(d)t)². The original sum of squared errors for all four outputs and the ridge penalty of 0.001 times the training sample count on non-intercept squared coefficients were unchanged. All clearance terms use metres. At inference the two predicted minima replace the training roles. Risk is clip(1 − g/0.1, 0, 1) for minimum clearance g. Δ is risk for smaller drive minus risk for larger drive. Negative values favor smaller drive.

On the 576 development starts the training clearance contrast RMSE at measured roles fell from 1.761 to 1.433 mm. In six grouped validation folds, risk contrast RMSE rose from 0.02933 to 0.03111. Correct directions fell from 547 to 543 of 558. Study C was inspected before designing this loss and is descriptive only. All seven original errors remained and one additional error occurred there. The candidate was frozen regardless of its validation performance.

## Design and results

Study D used 48 new layouts in the same scripted simulation family. Each layout varied one pedestrian in a distance-by-speed factorial design with four starts. The front pedestrian varied in 24 layouts and the rear pedestrian in 24. Each start had a nominal continuation and two 0.2 s drive perturbations at 1 s, followed by the same frozen recurrent controller. Prediction used six scans over 270 degrees and the prescribed actions. No predictor controlled a trajectory. No coefficients were fitted to Study D.

Of 576 trajectories, 576 reached the goal, 0 ended in collision, 0 crossed a boundary and 0 timed out. None were missing. Safe arrival required a minimum clearance of 0.05 m throughout. Nominal, smaller and larger drive yielded 104, 93, 111 safe arrivals respectively. These are intervention outcomes under fixed continuation.

Regression includes 192 starts. Direction scores require a prefix minimum of at least 0.05 m and |Δ| ≥ 0.01. Predicted magnitudes at most 10⁻¹² count as ties and receive no credit. Safety subsets include all relevant starts, independently of direction eligibility.

|Model|RMSE|MAE|Correct direction|Only smaller safe among interventions|Only smaller safe among all three|
|---|---:|---:|---:|---:|---:|
|Direct ridge|0.05368|0.04365|162/189|9/10|4/5|
|Direct ReLU ensemble|0.03663|0.02735|175/189|9/10|4/5|
|Sorted clearances|0.05435|0.04418|161/189|9/10|4/5|
|Estimated speeds only|0.05914|0.03779|155/189|7/10|4/5|
|Motion features removed|0.09495|0.07085|115/189|7/10|4/5|
|Original person-specific|0.03254|0.02422|182/189|10/10|5/5|
|Joint supervision|0.03367|0.02560|182/189|10/10|5/5|

|Contrast in absolute error|Mean difference|Layout bootstrap 95% interval|Layouts with lower error|
|---|---:|---:|---:|
|Joint minus original|+0.001376|[0.000262, 0.002432]|15/48|
|Joint minus direct ensemble|-0.001747|[-0.005815, 0.002271]|27/48|
|Original minus direct ensemble|-0.003124|[-0.007061, 0.000841]|28/48|

Intervals use 2,000 percentile bootstrap draws of whole layouts. They condition on the fitted estimators and controller. No multiplicity correction was applied. Each pair requires two correct directions. The diagonal compares far-fast with near-slow and is excluded from the primary pairs.

|Pedestrian varied|Pair group|Layouts|Direct ensemble|Original|Joint|
|---|---|---:|---:|---:|---:|
|front|Primary reversals|20|33/39|39/39|39/39|
|front|Primary same direction|24|50/55|51/55|51/55|
|front|Distance held, reversed|20|31/34|34/34|34/34|
|front|Speed held, reversed|5|2/5|5/5|5/5|
|front|Diagonal, reversed|14|13/14|14/14|14/14|
|rear|Primary reversals|15|22/29|25/29|25/29|
|rear|Primary same direction|24|54/63|57/63|57/63|
|rear|Distance held, reversed|15|15/18|15/18|15/18|
|rear|Speed held, reversed|11|7/11|10/11|10/11|
|rear|Diagonal, reversed|3|1/3|1/3|1/3|

Among 189 eligible starts, a deterministic rule using only the two true lateral distances at the decision time could score at most 137 correct directions. A rule using only the true speeds could score at most 173. Each matched reversal forces one error for a rule that sees identical inputs at its endpoints. The bounds do not apply to noisy laser estimates, action values, beam changes or combinations of cues.

![Paired layout errors and matched reversal counts](T1015_FIGURE_D.png)

## Interpretation

Joint supervision preserved all ten smaller-only cases but improved none of the seven directional errors. It increased absolute error in 33 of 48 layouts. The 95% interval comparing the original estimator with the direct ensemble still included zero. Only three rear diagonal reversals were observed, below the planned minimum of four. Both person-specific estimators correctly ranked both endpoints in just one of the three. All 17 diagonal reversals across both sides were consistent with favoring larger drive in the fast condition and smaller drive in the slow condition.

Two errors, D128 and D141, favored smaller drive when only larger drive was safe. Conversely, the one erroneous preference for larger drive, D142, occurred when all three trajectories were safe. Reading the predicted clearances at the measured limiting roles corrected only D86. In the remaining six errors the limiting pedestrian changed between actions. Five of the six had both roles identified correctly. This post hoc check uses information unavailable at inference.

In rear layout 35, the four measured preferences in far-slow, far-fast, near-slow and near-fast order were smaller, larger, smaller and larger. Both person-specific estimators predicted smaller, smaller, larger and larger. They missed both matched-distance reversals while preserving the identity of the limiting pedestrian at both diagonal endpoints. The four comparisons share one layout. Across 45 layouts with four eligible starts, the original and joint estimators each got all four directions right in 39 layouts, versus 32 for the direct ensemble. This full-layout count is exploratory.

The evaluation concerns local action ranking under a fixed continuation. It cannot establish policy improvement, a unique timing mechanism or safe control with occluded pedestrians. The two additional loss terms were tested together. No conclusion about the effect of either term in isolation follows.
