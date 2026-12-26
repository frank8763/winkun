# Estimating how one control decision changes pedestrian clearance

*English manuscript sections for the completed experiments. The proposed auxiliary objective in the final section has not been used to train a policy.*

## Why the action matters

Braking in front of a crossing pedestrian can leave the rear of the vehicle in another pedestrian's path. A predictor may identify a close encounter without telling the controller whether to brake or accelerate. We ask whether two commands issued after the same observation history lead to different clearances, whether the vehicle can predict the direction of that difference, and whether the resulting update improves navigation from new starting states.

Two aspects of our design have direct precedents. [Caruso et al.](https://www.mdpi.com/2075-1702/11/2/268) used past observations to infer the positions of surrounding obstacles through an auxiliary task. Their [implementation](https://github.com/EnricoReg/asynch-rl/blob/main/asynch_rl/nns/robot_net.py#L145-L200) shares convolutional features between the controller and the auxiliary output. The vine procedure in [Schulman et al.](https://proceedings.mlr.press/v37/schulman15.pdf#page=4) evaluates multiple actions from a common simulator state. Our experiments use matched observation histories to measure how one drive and steering command changes whole-body clearance under a specified continuation policy. A further question is whether this difference is a useful training signal for recurrent memory when pedestrians leave the sensor's field of view.

## Vehicle, information and outcomes

A single recurrent policy receives 48 transformed laser ranges, nine vehicle and goal features and the previous two-dimensional executed command. A 32-unit encoder and a 24-unit gated recurrent layer produce two latent means. The hyperbolic tangent maps them to bounded drive and steering commands at 5 Hz. The deployed policy has 6,146 parameters. It receives no pedestrian identifiers, privileged positions, planner output or waypoints. Pedestrians follow prescribed paths and do not react to the vehicle. We stratify starts by whether the initial conflict is tighter in front of or behind the vehicle. The front and rear labels identify pedestrians by initial position, irrespective of the point of impact.

The simulator checks contact, boundary exit, arrival within 0.20 m of the goal, and timeout in that order. A run lasts at most 8,400 steps of 2 ms each. Let \(G\) indicate arrival, \(F\) indicate contact or boundary exit, \(d_T\) denote the final distance to the goal in metres and \(n\) denote the number of steps. The task return is \(R=2G-F-0.35d_T-0.20n/8400\). We measure minimum clearance \(g\) over all pedestrians and all sampled frames, including the common prefix. Contact sets \(g=0\). The training cost is \(C=\operatorname{clip}(1-g/0.10,0,1)\). The primary endpoint, safe arrival, requires both arrival and \(g\geq0.05\) m. This definition gives no guarantee between sampled frames. We report contacts after less than 0.025 m displacement in the final second separately.

## Matched action sampling and local estimation

We used the [same starting weights](T979_POLICY_RESULTS.md) for 48 new training starts, balanced across the two strata. Each start yielded a deterministic reference trajectory and four perturbations. At \(t=1.0\) s, we reproduced the reference history \(H\) and drew independent latent commands \(z_i=\mu_\theta(H)+\sigma\odot\epsilon_i\), where \(\epsilon_i\sim\mathcal N(0,I)\) and \(\sigma=(0.40,0.31)\). We executed \(\tanh z_i\) for 0.2 s. Each branch then resumed deterministic control using its own measurements and the same frozen weights. Two disjoint pairs were specified before observing outcomes. The vehicle never selected a branch.

For \(q\in\{R,-C\}\), each pair estimates the gradient with respect to the standardized latent mean by

\[
y_q=\tfrac12(q_1-q_2)(\epsilon_1-\epsilon_2).
\]

The cross terms have zero expectation by independence. The remaining two terms give the Gaussian score estimate for a single stochastic decision with a fixed prefix and continuation policy. Averaging both pairs gives one vector per start. Reusing the updated parameters at every decision can also change the prefix. We therefore evaluate the updated controller from reset on separate starts.

We assessed an action-dependent control variate following the distinction between prediction error and gradient variance emphasized by [Tucker et al.](https://proceedings.mlr.press/v80/tucker18a.html). All samples from a start stayed together in six-fold cross-fitting. For each held-out pair, the estimator subtracted the predicted cost difference from the measured difference and added back the mean action derivative through the tanh transformation. We mapped each of the two estimates per start to parameter space and computed half the squared norm of their difference. The [full specification](T981_CONTRAST_PROTOCOL.md) fixes the kernel, regularization, thresholds and comparisons.

## Policy update and evaluation

Let \(J\) stack the Jacobians of the standardized latent means at the 48 training histories, \(K=JJ^\top\), and \(\lambda=0.01\,\mathrm{tr}(K)/96\). We computed \(v_q=J^\top(K+\lambda I)^{-1}y_q\) for the stacked return and negative-cost signals. The four policies were the frozen controller, a return-only update, a return-plus-measured-cost update, and a variant constraining the mean first-order shift contributed by the cost update. With \(M\) averaging each output dimension across starts and \(Q=J^\top(K+\lambda I)^{-1}M^\top\), the variant replaces \(v_{-C}\) with \(v_{-C}-Q(MJQ)^{-1}MJv_{-C}\). This restriction holds at the sampled histories to first order. It does not constrain collision probability.

The three trainable policies took one full-network step each. A common multiplier bounded the parameter step norm by 0.18 and the linearized average latent KL divergence by 0.005. We checked realized mean and maximum KL against limits of 0.02 and 0.10, respectively. We froze all weights before testing each policy on the same 32 unseen starts, 16 per stratum. Safety gains and losses were counted by start. Stratified resampling kept all arms for a given start together. The experiment used one initialization.

## Results and interpretation

In the [intervention study](T980_LOCAL_RESULTS.md), 17 of 96 pairs from 13 of 48 starts differed in safe arrival. Seven of 20 initially unsafe starts produced at least one safe branch. Ten of 28 initially safe starts also produced an unsafe branch. These counts describe what happened under exploration. They do not measure the performance of a deployable controller.

In the [prediction study](T981_CONTRAST_RESULTS.md), six packets of history gave the correct direction for 23/49 pairs with an absolute measured cost difference of at least 0.01. This included 10/24 front and 13/25 rear pairs. The corresponding result for current input alone was 22/49 overall. The six-packet model increased the parameter-space dispersion estimate from 2.33453 to 2.94638. We therefore used measured outcomes alone in the [policy updates](T982_LOCAL_RESULTS.md).

All four policies reached the goal on 28/32 starts and met the clearance criterion on 20/32. Each had one front and three rear collisions. None timed out or left the permitted area. Each pair of policies agreed on the endpoint at every start. A bootstrap restricted to those starts cannot generate unobserved disagreements. The data provide no evidence of a gain and cannot establish population equivalence.

The [timing study](T983_TIMING_RESULTS.md) tested whether a trigger based on approaching laser returns could allocate interventions to more informative decisions. It covered 22/24 front starts and 0/24 rear starts. The time-matched control assigned the trigger time of another start with the same stratum and crossing direction. Only 20 front starts contributed pairs to both arms. Neither arm produced a safe alternative for an initially unsafe start. The support requirement for policy training failed, so the study ended without an update.

A retrospective sensor audit clarified the timing problem. In 22 rear starts the rear pedestrian entered the 0.10 m band. All 22 were still detectable at the 1.0 s intervention. At the final decision at or before entry, 21 were entirely beyond the laser field of view. The median time between the last return and band entry was 0.825 s. The observed early interventions cannot identify the effect of changing an action after the pedestrian has disappeared. That question requires fresh branches with a common prefix at the later decision.

## Proposed extension and a discriminating control

A future training-only head could predict the difference in peak costs accrued **from the decision onward**. This changes the label relative to the completed experiment, which measured whole-trajectory cost. The safety endpoint would continue to cover the complete episode. Write \(e_i=f(h,a_i)-C_i^{\mathrm{future}}\). The ordinary action-conditioned regression loss satisfies

\[
\tfrac12(e_1^2+e_2^2)=\tfrac14(e_1+e_2)^2+\tfrac14(e_1-e_2)^2.
\]

Optimizing only the second term removes errors common to both actions. It also discards information about whether both actions are hazardous. A matched comparison must therefore include the same action-conditioned head trained on both terms, alongside controls with no auxiliary task and with action-independent risk supervision. The sampled actions and labels would be held fixed for the auxiliary gradient. Only the encoder, recurrent state and auxiliary head would receive that gradient. At deployment the head would be removed. Any claim of improved navigation would require reproducible gains in safe arrival without losing ordinary arrivals or transferring collisions from one side to the other.
