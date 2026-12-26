# From paired interventions to action-conditioned clearance bounds

*Methods draft for the training-only study. The control policy is held fixed throughout this study. All design constants are specified in the [registered protocol](T969_SCALE_PROTOCOL.md).*

## What the vehicle observes

At 5 Hz the vehicle receives 48 laser ranges, nine onboard state and goal features, and the two control values executed at the previous decision. The recurrent controller encodes each packet in 32 units, updates a 24-unit gated recurrent state and produces bounded drive and steering commands. Physics advances at 2 ms intervals. The controller has no pedestrian identifiers, global map, waypoints or external planner. The simulator exposes pedestrian trajectories and vehicle geometry only for constructing controlled experiments, computing outcomes and auditing sensors. The clearance estimator described below is evaluated offline. It never selects an action for the vehicle.

## Paired interventions under partial observation

A family contains two histories that differ in the motion of one pedestrian. At the branching time, 2.0 s after reset, the two directions share the same pedestrian positions, vehicle integration state, proprioceptive inputs, previous control and current laser packet. Their earlier laser measurements differ. We require bitwise equality of the specified common inputs. The recurrent state may differ across directions. Within each direction, four branches share the entire history and recurrent state up to the intervention. Each branch applies a distinct combination of positive or negative full drive and steering for nine decisions. The same frozen recurrent policy then resumes control until first contact or 6.4 s after reset. Pedestrians follow prescribed motions and do not react to the robot.

Let \(H_{ir}\) be the eleven packets available at the branching time for family \(i\) and motion direction \(r\). Let \(a\) denote one of the four interventions. The outcome \(Y_{ira}\) is minimum sampled body clearance to either nearby pedestrian from the branch time through termination, clipped to \([0,0.25]\) m. Contact sets the outcome to zero. A third pedestrian is independently checked to remain beyond 0.15 m. A branch meets the clearance criterion if it completes the observation window without contact and \(Y_{ira}\geq c\), where \(c=0.05\) m. We separately count violations in the common prefix. A completed window does not establish that the robot reached its goal. The intervention estimates the joint effect of a sustained command and the subsequent policy response.

## Estimating heterogeneous error

We split 128 independent geometries into 64 fitting, 32 calibration and 32 evaluation families. All eight observations from a family stay together. Each group of 32 families contains 24 flank encounters and four crossings in front and behind the vehicle, respectively. We apply a fixed angular smoothing filter to the complement of the normalized laser ranges. A Gaussian kernel ridge regressor predicts the four outcomes from the concatenated history. We center each target using its fitting mean, use the median nonzero squared distance between fitting inputs as the kernel bandwidth in \(\exp(-\|x-x'\|^2/b)\), and add 0.1 to the kernel diagonal.

The two calibration methods share a single fitted predictor \(m(H,a)\). To learn an error scale, we divide the fitting families into eight folds of eight. For each fold, the other 56 families determine the target means, bandwidth and coefficients. The resulting out-of-fold predictions define the scale targets

\[
T_{ira}=\log \max\{\epsilon,|Y_{ira}-m^{(-k(i))}(H_{ir},a)|\},\qquad
s(H,a)=\max\{\epsilon,\exp(g(H,a))\}.
\]

Distances are expressed numerically in metres. We set \(\epsilon=10^{-4}\) to keep the logarithm and normalization finite. The second regressor \(g\) uses the same fitting rule as \(m\). Its output models log absolute error. It gives neither a collision probability nor an estimate of a particular upper quantile of the signed error. Fitting the scale from 56-family residuals and deploying it with a 64-family predictor can introduce a mismatch.

## One-sided calibration and evaluation

Each calibration family contributes one score,

\[
R_i=\max_{r,a}\left[ \frac{m(H_{ir},a)-Y_{ira}}{s(H_{ir},a)} \right]_+,\qquad
L(H,a)=m(H,a)-R_{(30)}s(H,a).
\]

Here \(R_{(30)}\) is the thirtieth smallest of 32 scores, recomputed separately for each method. With \(s\equiv1\) this gives a common subtraction. For any positive constant scale the score and scale factors cancel. We check that identity numerically. An action-dependent scale can change the drive or steering ranking. We therefore report directional discrimination separately from the decision \(L\geq c\).

The normalization follows the locally adaptive split-conformal construction of [Lei et al.](https://arxiv.org/pdf/1604.04173v2#page=31). We use a one-sided maximum across paired directions and actions, with out-of-fold errors for scale fitting and a disjoint calibration set. The usual rank interpretation requires exchangeability of family scores. Fixed layout quotas do not establish this property. We report the observed fraction of evaluation families satisfying all eight lower bounds. Marginal coverage alone cannot justify a safety claim for accepted actions or for a deployed policy, consistent with the limitations discussed by [Barber et al.](https://arxiv.org/pdf/1903.04684v2#page=3).

We count every sub-threshold branch that is incorrectly accepted, every accepted contact and every release at a root with no feasible action. A feasible root is retained only if at least one *same* branch is both feasible and accepted. We report retention for brake-only and drive-only roots, with 10,000 paired bootstrap draws over families for the difference in overall retention. The bootstrap conditions on fitted models and does not capture retraining variability. A secondary regressor uses the current packet and the minimum previous range of each beam without temporal ordering. Its performance tests a possible history shortcut.

## A diagnostic limit on calibration alone

For a fixed fitted model, write \(z=(m-c)/s\). An intervention passes if \(z\geq q\), where \(q\geq0\). Within the evaluation set, a feasible root cannot be retained at zero misses if every feasible intervention there has a score no greater than that of at least one unsafe intervention. Moreover, no nonnegative correction can recover a root whose feasible interventions all have \(m<c\). The number of feasible roots outside the union of these two exclusions upper-bounds zero-miss retention for this ranking. This calculation uses evaluation outcomes only for diagnosis. It supplies no new cutoff, fitted parameter or control action. The [pre-specified derivation](T969_SCALE_NOTE.md) separates limitations of the prediction from rejections introduced by calibration.

## Scope of the policy claim

One control step lasts 0.2 s. Sustained interventions span 1.8 s and need not identify the local effect of one action near the current policy. A subsequent policy study would have to establish that effect on independent training environments before using differences in predicted risk as a policy-learning signal. Actual navigation efficacy requires a separate closed-loop comparison with matched observations, vehicle constraints, training budgets and safety auditing.
