# Q1-readiness plan for the retention line

## Decision from the current evidence

T808 and T809 establish that the corrected `G`, `M_cmd`, and `M_state` semantics run natively and preserve the tested old, recent, and held-out tasks on two seeds. T807 supplies one seed-0 old-task failure in the unprojected arm and its avoidance by `M_state`. Seed 1 gives the same retention outcome for all three arms. The present result is therefore a reproducible safety and mechanism observation, not a demonstrated anti-forgetting improvement.

The Q1 target requires a new prospective claim. It should be stated before any new native run as follows:

> Under a fixed multi-batch forgetting stress protocol, a state-and-command consequence gate reduces old-task failure relative to unprojected replay and command-only gating, while preserving new-task and held-out success at matched interaction, parameter, and compute budgets.

If this claim fails, the paper should keep the negative result and target a Q2 methods or control venue. The experiment must not be reframed after seeing outcomes.

## Method to freeze

The candidate is a single PPO update pipeline with four explicit components.

1. **Unprojected replay baseline**. Replays the same old and new records with the current PPO objective.
2. **Command gate**. Rejects or scales an update when post-Adam executable commands on retained histories exceed a fixed command margin.
3. **State gate**. Adds a recurrent-state deviation margin to the command gate. The recurrent carry is reconstructed from the candidate's own causal history.
4. **Consequence gate**. Weights retained records by a pre-update closed-loop consequence label computed from a fixed native probe. The label is frozen before the update and cannot use post-update outcomes.

The full candidate is the state gate plus consequence-weighted replay. The update is accepted only after the actual Adam step and the same post-update executable-command and state checks. A failed acceptance is recorded as a failed update and does not trigger a hidden retry, seed change, or threshold search.

The gate is a conditional acceptance mechanism. It must leave updates unconstrained when retained-task margins are inside the frozen limits. This distinguishes protection from permanently freezing the policy.

## Prospective evaluation

Freeze the task IDs, reset states, old/new/held-out split, stress order, seeds, thresholds, and stopping rule in a protocol file. Do not select tasks from the outcome. Keep `dev_task6_00`, its derivatives, and `dev_task6_23` excluded.

Use five independent learning seeds, three task families, and four arms: unprojected replay, command-only, state-only, and full consequence-state. Each seed must contain the same old, recent, and held-out panels. The learning interaction, PPO minibatches, parameter count, number of Adam steps, and evaluation budget must match. The primary endpoint is old-task loss per seed after the stress sequence.

Report the following for every seed and family:

- old-task success and loss, including collision and timeout separately
- recent-task success
- held-out-task success
- post-update command and recurrent-state deviation
- fraction of updates accepted, scaled, or rejected
- parameter count, interaction steps, wall time, and stored bytes

Use paired bootstrap or an exact paired test over the frozen task panel, with confidence intervals. The paper must show the per-seed values, not only pooled averages.

## Pass and fail gates

The Q1 evidence gate passes only if all conditions hold.

1. The full candidate has a pre-registered lower confidence bound showing fewer old-task failures than both unprojected replay and command-only gating.
2. Recent and held-out success do not fall below the unprojected baseline by more than the pre-registered tolerance.
3. The effect appears in at least four of five seeds and in at least two task families.
4. The full candidate's update acceptance rate is nonzero on every seed and does not collapse into a frozen policy.
5. The advantage survives the state-only and command-only ablations and a matched replay baseline.
6. All evaluation panels are independently auditable, with no forbidden task access and complete raw-record readback.

Any failed condition blocks a Q1 claim. It does not justify a new threshold, seed, task, or stopping rule within the same protocol.

## Submission decision

If the gate passes, the paper can be written as a continual-RL method with an executable closed-loop retention contract and consequence-conditioned update acceptance. A Q1 submission becomes defensible for a control, robotics, or intelligent-transport venue only after adding domain-relevant validation.

If the gate fails, preserve the failure as the main result and submit a narrower mechanism and reproducibility paper. Do not call the current T807–T809 observation a Q1-level anti-forgetting algorithm.

No native run is launched by this document. It is a frozen decision rule for a separately authorized experiment.

