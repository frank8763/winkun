# Primary-method review informing T813

## Safe policy improvement with baseline bootstrapping

SPIBB explicitly separates a baseline policy from the learned policy and bootstraps to the baseline in poorly supported state-action pairs. Its safety claim is tied to fixed-data support and a performance criterion, rather than average action fit. This motivates keeping the old-task acceptance gate separate from the new-task improvement objective. T813 adopts that separation as an engineering principle, but it does not claim SPIBB's theorem because this Stage setting is recurrent, continuous, and native closed-loop.

Source: Laroche, Trichelair, and Combes, *Safe Policy Improvement with Baseline Bootstrapping*, ICML 2019. https://proceedings.mlr.press/v97/laroche19a.html

## Experience replay for continual learning

CLEAR combines fresh and replayed experience for continual reinforcement learning. Its contribution is a replay protocol with policy and value consistency terms, not an outcome gate. This supports treating replay composition and acceptance as separate ablations. T811 showed that changing the acceptance rule can alter the whole action field, so T813 freezes the candidate update before evaluating an acceptance rule.

Source: Rolnick et al., *Experience Replay for Continual Learning*, NeurIPS 2019. https://proceedings.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf

## Safe policy learning for continuous control

Chow et al. formulate policy updates with state-dependent safety constraints and project policy parameters or actions to maintain near-constraint satisfaction during learning. This is close in spirit to a command/state acceptance gate, but the constraint is derived from a Lyapunov safety condition. Stage's current gate has no such model-based certificate, so it must be presented as an empirical executable-command contract rather than a formal safety guarantee.

Source: Chow et al., *Safe Policy Learning for Continuous Control*, CoRL 2020. https://proceedings.mlr.press/v155/chow21a.html

## Consequence for Stage

The useful design boundary is therefore three separate objects. Replay defines what the update learns from. The candidate update defines the proposed policy change. The acceptance rule evaluates the same candidate against a baseline-retention contract. A terminal outcome label can inform that evaluation only if it is frozen before deployment and visibly separates success, collision, and timeout. T813 tests this data contract without claiming online risk prediction or a formal guarantee.

## Held-out acceptance and risk labels

Thomas, Theocharous, and Ghavamzadeh's High Confidence Policy Improvement evaluates one frozen candidate on reserved data and returns it only when a lower confidence bound clears the baseline. This supports reserving a single held-out acceptance panel and avoiding post-hoc threshold or candidate search. T813 does not have the support, independent sample size, or importance-ratio contract needed for that guarantee.

Source: https://proceedings.mlr.press/v37/thomas15.html

Recovery RL learns an action-conditioned risk critic from violating transitions and uses a safe-set test to select a recovery action. T813's ordinal terminal labels are not an action-conditioned risk critic and cannot justify a recovery intervention. A future risk mechanism would need transition-level future-event labels and a separate recovery policy evaluation.

Source: https://arxiv.org/abs/2010.15920

Constrained Policy Optimization and risk-constrained RL use explicit cumulative cost constraints or tail-risk objectives. They provide useful language for a future baseline-relative acceptance test, but T813 has no cost-return estimator or theoretical constraint certificate. The current claim remains empirical consequence weighting.

Sources: https://proceedings.mlr.press/v70/achiam17a.html and https://jmlr.org/papers/v18/15-636.html

