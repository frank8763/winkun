# Direct on-policy learning does not require an existing successful expert

Reviewed 2026-11-28; source review only. No launch, policy forward, fitting, model/native import, raw-trajectory access or original-evidence modification.

## Answer and primary-source facts

**Neither an exact match to a historical successful state nor a preexisting successful recovery demonstration is a necessary prerequisite for direct on-policy score-function RL.** Those are different questions from whether copied expert actions or an off-policy risk critic have adequate evidence.

[Sutton, McAllester, Singh and Mansour (1999), Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://proceedings.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf), §1, Theorem 1 and the following REINFORCE paragraph, obtains the performance gradient from the policy's own visitation distribution, action probabilities and action values. Actual sampled returns can replace the unknown action value. §3 explains action-independent state baselines. The theorem does not require demonstrations, repeated identical states, or an accurate learned critic. Its differentiability and sampling assumptions remain material; it is not a guarantee of useful finite-budget exploration or global success.

**Inference from the score identity:** for a fixed start distribution, complete trajectories sampled under the current policy give

`gradient E[R] = E[R * sum_t gradient log pi_theta(u_t | history_t)]`.

Here history includes recurrent information; `u` may be the sampled latent before the declared action transform. Policy-independent dynamics and transforms need not be differentiated. Likelihoods must describe the actual random generator. A Gaussian density evaluated at a clipped executed endpoint generally does not describe that generator. No independent successful state match appears in this identity.

## What all-failure data do and do not imply

For a success-only terminal return, all observed failures have return zero, so the unbaselined empirical score estimate is zero. Centering identical terminal values or differencing equal-return peers also gives zero. With constant nonzero failure penalties and another baseline, a finite estimate can instead contain sampling noise; that is not evidence of a useful success direction. If every supported trajectory truly has the same return, the expected gradient is zero. Observing finitely many failures does not establish that universal premise.

Thus sparse failure-only data can provide no empirical contrast for a particular estimator and objective. This does not make all policy-gradient learning impossible. A prospective, action-dependent dense return or exploration objective could vary before any success appears. Whether it leads to native safe GOAL is a separate empirical question. Entropy or longer survival alone supplies no such guarantee.

## Local source facts and the crucial distinction

[T751 objective.py](../../../experiments/t751_committed_recovery_rl/objective.py) declares `safe_GOAL - unsafe + .25 * occupancy`, with a finite progress/occupancy calculation and explicit censoring checks. [t751_learning.py](../../../experiments/t751_committed_recovery_rl/t751_learning.py), `pack`, `latent_score` and `step`, checks retained current-policy locations, scores raw Gaussian draws and differences two peers' returns. Equal returns cause explicit `NO_SIGNAL`; occupancy differences can generate a score update even when both peers fail. This is a source-level reading, not a fresh validation or execution.

**Inference:** a score estimator may be unbiased for the declared surrogate's expected return while that surrogate is biased relative to the desired native safety/task endpoint. These are distinct meanings of bias. Independent peer baselines require their sampling independence; clipping gradients and applying Adam also do not preserve an unrestricted unbiased parameter-update claim.

## Alternative design requirements; no admission

A future direct learner must declare its sampling policy, latent/executed action transform, recurrent history, continuation, complete return and censoring rules before collecting fresh eligible trajectories. It must identify which objective can supply contrast without successes, justify its relation to native outcomes, and measure acquisition separately from retention using locked evaluation and bounded resources. Historical owned interventions are not retroactively on-policy samples.

Off-policy action-risk gradients require justified action support and value/ranking accuracy under the intended continuation. Constant binary labels and timing changes alone do not qualify that critic. Copying expert actions requires evidence that the proposed teacher and conditioning are applicable and useful; exact equality of every state is not a universal prerequisite there either. A zero exact-match search proves neither lack of generalizable support nor expert qualification.

The [improvement decision](IMPROVEMENT_DECISION_20261128.md), [continuous-signal review](CONTINUOUS_FAILURE_SIGNAL_REVIEW.md) and [current status](../../RESEARCH_STATUS.md) retain authority: T759's failed gate and expired T762 remain unchanged. This conceptual alternative grants no exploration/learning eligibility, protocol registration or revival. No method-originality claim is made.
