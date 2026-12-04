# Innovation direction after primary-method review

## Proposed contribution

The candidate method is a consequence-conditioned, conflict-aware replay controller for recurrent PPO navigation.

For each retained historical prefix, the memory stores the observation prefix, recurrent carry reconstruction contract, executed action sequence, terminal outcome, and a verified intervention window. At each PPO update, the controller assigns replay weight from two signals.

1. Closed-loop consequence measures whether the prefix changes the terminal outcome under the current policy.
2. Gradient conflict measures whether the prefix gradient opposes the current-task PPO gradient.

The candidate update is then evaluated after clipping and Adam. The method records the final executable command sequence and rejects or rolls back an update when the retained prefix loses its action margin or the update violates the declared replay gate.

This combines three signals in one update rule. Outcome-only replay, gradient-only replay, and uniform replay are separate ablations. The action audit is part of the update acceptance contract, rather than a post-hoc evaluation.

## What is already established by prior work

- Policy Consolidation preserves past policies with a multi-timescale cascade. It does not use closed-loop terminal consequences or post-Adam executable-command checks. https://proceedings.mlr.press/v97/kaplanis19a
- RECALL combines replay with adaptive target normalization and policy distillation to address plasticity and forgetting in continual RL. It does not select replay by verified navigation consequences or inspect final actuator commands after Adam. https://arxiv.org/abs/2311.11557
- Continual-Dreamer studies selective replay and continual exploration with a world model. It does not target recurrent PPO navigation with a consequence-labelled action contract. https://proceedings.mlr.press/v232/kessler23a.html
- Generalizable Episodic Memory uses episodic memory for rapid reuse of successful strategies. It does not provide a consequence-and-conflict replay rule for catastrophic forgetting in recurrent PPO. https://proceedings.mlr.press/v139/hu21d.html
- Recent policy-improvement-guided replay work selects replay using policy likelihood changes. This supports the importance of policy-improvement signals, while leaving the closed-loop actuator audit and navigation consequence labels as separate questions. https://arxiv.org/abs/2611.25989

These differences define a testable gap. They do not establish novelty or effectiveness until the controlled ablations are complete.

## Required experiment

The corrected three-arm panel must compare U, G, and C under identical replay bytes, PPO data, Adam state, update count, and task seeds.

- U uses uniform replay.
- G uses conflict-stratified replay.
- C uses consequence and conflict weighting plus the post-Adam executable-command audit.

The next native action must use the corrected held-out contract. The previous partial action remains a separate partial result and is not merged into the new panel. The final paper claim requires multiple seeds, task-family separation, a strong replay or policy-distillation baseline, and held-out navigation evaluation.
