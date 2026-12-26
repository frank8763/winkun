# Study C. Testing a direct nonlinear regressor under crossed pedestrian speeds and distances

## Motivation and models

Two explanations remained after the first two panels. Taking a minimum over predicted clearances can express piecewise responses that a direct quadratic regressor cannot. In addition, the farther endpoint favored smaller drive on every eligible reversal in Study B. We therefore fitted one direct nonlinear comparator and fixed the weights and analysis plan before collecting the new factorial panel. We computed predictions after collection.

All readouts used the same six frames and command pair. Eight independently initialised networks mapped the same 21 standardised inputs through two 64-unit ReLU layers to one standardised cost difference. We retained all members, averaged the outputs and clipped the final contrast to [−1, 1]. Each member had 5,633 parameters. This comparison gave direct regression a larger parameter and optimisation budget. Supplement S2 gives the initialisation, objective and optimisation schedule. We used six layout-grouped folds of the original 576 development starts, then fitted the final ensemble on the full development set. No evaluation labels entered a fit.

Development RMSE fell from 0.05314 with direct ridge regression to 0.03585 with the ensemble. The corresponding MAEs were 0.04254 and 0.02719. Studies A and B had already been inspected and remain descriptive for this comparison. The paired MAE differences for person-specific prediction minus the ensemble were -0.00538 in A and -0.00328 in B, with layout intervals of [-0.009401, -0.001206] and [-0.007071, 0.000091]. Both methods ranked nine of ten smaller-only cases correctly in B, with different errors at B81 and B130.

## Crossed design and estimands

We generated 48 new layouts in the same local simulation family. We varied the front pedestrian in 24 layouts and the rear pedestrian in the other 24. Each layout fixed the other pedestrian and crossed far versus near with slow versus fast. Front and rear distances differed by 0.050 and 0.070 m at the decision, respectively. Speed differences were 0.040 and 0.046 m/s. The first half-second compensated for the change in subsequent speed, matching positions at both 0 and 1 s across the speed factor. This did not match the intermediate scans or vehicle motion. The farther and faster pedestrian crossed the initial vehicle axis before the nearer and slower one in every layout.

Each start yielded a nominal trajectory and two single-step interventions followed by the same frozen policy. We assessed all 192 contrasts, including weak contrasts, and resampled 48 entire layouts with replacement 2,000 times. Percentile intervals condition on the fitted predictors and policy. They do not correct for multiple comparisons. Directional accuracy required a prefix clearance of at least 50 mm and an observed contrast magnitude of at least 0.01. We scored a pair only when both endpoints were eligible and counted a success only when both directions were correct. Ties received no credit.

## Results

| Estimator | RMSE | MAE | Correct eligible directions | Smaller alone safe among interventions, correct |
|---|---:|---:|---:|---:|
| Direct ridge | 0.05687 | 0.04469 | 164/190 | 11/13 |
| Direct ReLU ensemble | 0.03915 | 0.02931 | 179/190 | 12/13 |
| Rank-sorted clearances | 0.05654 | 0.04426 | 163/190 | 11/13 |
| Estimated speeds only | 0.05835 | 0.03703 | 156/190 | 11/13 |
| Without pedestrian speed or time | 0.09318 | 0.07335 | 110/190 | 7/13 |
| Person-specific clearances | 0.03448 | 0.02724 | 183/190 | 13/13 |

The paired MAE difference against the ensemble was -0.002073, with a 95% layout interval of [-0.005561, 0.001542]. The interval includes zero, so this comparison does not establish a reliable advantage. Person-specific prediction had lower MAE in 27/48 layouts. Removing one layout at a time gave differences ranging from -0.002967 to -0.001395.

| Changed person | Contrast | Reversals (layouts) | Both correct, ensemble | Both correct, person-specific | Stable beams, person-specific | Same-direction pairs, person-specific |
|---|---|---:|---:|---:|---:|---:|
| Front | Matched distance | 34 (19) | 29/34 | 33/34 | 27/27 | 12/12 |
| Front | Matched speed | 3 (3) | 3/3 | 3/3 | NA | 42/43 |
| Front | Far-fast vs near-slow | 15 (15) | 10/15 | 14/15 | 1/1 | 8/8 |
| Rear | Matched distance | 27 (21) | 26/27 | 24/27 | 19/21 | 18/21 |
| Rear | Matched speed | 15 (15) | 11/15 | 12/15 | 1/1 | 30/33 |
| Rear | Far-fast vs near-slow | 6 (6) | 6/6 | 3/6 | NA | 15/18 |

The first two contrasts form the four primary edges of each layout. The last compares a diagonal and is reported separately. Counts share starts and layouts. Stable beams retain the same membership for the changed pedestrian in all four interior scans. NA denotes empty support.

In a supplementary bound, we partitioned eligible starts into disjoint matched pairs for each factor. An eligible reversal forces at least one error from a deterministic function that sees only the fixed quantity. Even assigning the most favorable sign separately to each matched group, the maximum correct count was 129/190 for the two true decision-time lateral distances and 172/190 for the two true speeds. The ensemble and person-specific model achieved 179/190 and 183/190. This bound does not cover noisy scan-derived estimates, intermediate observations, vehicle responses or combinations of cues.

![Paired layout errors and counts by changed pedestrian](T1012_FIGURE_C.png)

**Figure C.** Each point averages four starts from one new layout. The diagonal marks equal absolute error. The table counts eligible reversals for which both endpoints are correct. The pooled criteria and stratum-specific checks are reported separately.

## Prespecified checks and limitations

Study C met 7 of eight pooled performance and completeness criteria and 5 of six side-specific shortcut checks. Criteria are conjunctive. A shortfall in the number of informative layouts leaves that comparison unresolved.

- RMSE below all four comparators passed.
- All four upper MAE limits below zero did not pass.
- Smaller-only directional retention passed.
- Complete measurements passed.
- Front pedestrian, pooled reversals passed.
- Front pedestrian, same-direction retention passed.
- Front pedestrian, matched speed passed.
- Front pedestrian, matched distance passed.
- Front pedestrian, far-fast versus near-slow passed.
- Rear pedestrian, pooled reversals passed.
- Rear pedestrian, same-direction retention passed.
- Rear pedestrian, matched speed passed.
- Rear pedestrian, matched distance passed.
- Rear pedestrian, far-fast versus near-slow did not pass.

The primary checks required lower RMSE and negative upper interval endpoints against direct ridge, the ensemble, sorted clearance and estimated-speed prediction. At least four smaller-only starts were required, with at least 75% correct and no decline from either direct predictor. Each side required at least eight primary reversal pairs from six layouts, two-thirds joint accuracy, a higher count than direct ridge and estimated speed, and a ratio of median absolute predicted to observed half-differences in [0.35, 1.65]. Among at least 12 same-direction pairs, the model had to retain at least 90% of a nonempty set of direct-ridge successes and match or exceed its total count. The matched-distance, matched-speed and conflict checks each required two-thirds joint accuracy and at least six, three and four reversal layouts per side, respectively. The conflict score also had to exceed the far-small, near-large rule.

Of 13 starts with only smaller drive safe among the interventions, nominal control was also safe at 5. Only 8 required smaller drive among all three recorded branches. The nominal, smaller and larger branches had 112, 106, 119 safe arrivals out of 192, respectively. Each branch followed the recorded intervention protocol. None used a predictor to select an action. The study made zero actor updates and supplies no estimate of the benefit of a learned control policy.

A post hoc review identified three missed rear reversals in the far-fast versus near-slow comparison. In all three, the error occurred at the near-slow endpoint. The identified limiting pedestrian was correct for both actions, yet the observed advantages of smaller drive were only 2.92, 1.21 and 1.05 mm. The three branches were all safe at each of these starts. The sign of the difference between the two predicted minima was wrong. On the front side, all three matched-speed reversals were correct, but these represented only three layouts. In the diagonal comparison all 21 reversals agreed with a fast-larger, slow-smaller rule. This additional comparison cannot separate speed from crossing order on its own.

The local test addresses the ranking of a prescribed pair under fixed controller continuation. These results do not identify a unique timing mechanism or establish improvements in navigation safety.
