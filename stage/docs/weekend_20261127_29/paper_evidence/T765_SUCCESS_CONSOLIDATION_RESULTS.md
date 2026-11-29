# T765 successful-trajectory consolidation

T765 converted retained stochastic successes into two deterministic safe arrivals on the exposed eight-start development panel. Relative to T763, safe arrivals increased from 1/8 to 2/8 and collisions decreased from six to three. The two new successes were in sector 2. The prior sector 0 success was lost, so the predeclared development gate failed. The source-start reproduction gate also failed, with one of two source starts reaching the goal safely.

## Fixed intervention and qualification

The training corpus contained all five safe T764 stochastic training records, selected before fitting by the original native GOAL, collision and boundary flags. These records contain 1,934 decisions across sectors 0 and 2. Causal reconstruction of each original policy's recorded actions passed. The new model reused the frozen normal representation and the same residual architecture, with a fresh zero final layer and Adam optimizer. The implemented residual head has 5,986 parameters, computed as 184×32+32+32×2+2. Earlier 6,018-parameter labels were arithmetic errors in the documentation.

Training minimized squared error to the recorded raw sampled actions, averaging equally over the two sectors and equally over episodes within each sector. It used exactly 256 full-corpus Adam updates at learning rate 0.0003 and a gradient norm cap of 1. The residual remained bounded by 0.3 per action coordinate. The final checkpoint was fixed in advance. This was offline behavioral cloning of the policy's own successful experience. The runtime used current observations and its own recurrent carry for each decision.

The preflight checked the source records, causal features, compact storage limit, two synthetic updates across three independent roles and an actual zero-physical-step native cancellation. Preparation first encountered a module-name collision and then a parameter-count assertion based on the incorrect historical label. Both occurred before any optimizer or native step. Their source snapshots and error logs were retained. Repairs stayed within the original preparation deadline.

The balanced training loss decreased from 0.0216640 to 0.00972822, a 55.095% reduction. This measures action fit on selected successful histories. Native evaluation supplies the navigation result.

## Deterministic native outcomes

| Development start | T763 | T764 | T765 |
|---|---|---|---|
| sector 0, offset −0.11 | Safe goal | Boundary and timeout | Boundary and timeout |
| sector 0, offset +0.11 | Boundary and timeout | Boundary and timeout | Boundary and timeout |
| sector 2, offset −0.11 | Collision | Collision | Safe goal |
| sector 2, offset +0.11 | Collision | Collision | Safe goal |
| sector 4, offset −0.11 | Collision | Collision | Collision |
| sector 4, offset +0.11 | Collision | Collision | Boundary and timeout |
| sector 6, offset −0.11 | Collision | Collision | Collision |
| sector 6, offset +0.11 | Collision | Collision | Collision |

The three avoided collision flags comprise two safe goals and one boundary/timeout failure. The source-start evaluations were one safe sector 2 goal and one sector 0 boundary/timeout failure. Boundary and timeout flags overlap within these records.

The development gate required at least three safe arrivals, at most four collisions and retention of T763's safe case. T765 satisfied the collision condition and failed the safe-arrival and retention conditions. The two source starts were also required to succeed safely, and that gate failed. The final policy is retained as research evidence.

## Independent verification and cost

All 256 formal updates were reproduced in a separate process, with exact source features, gradients and optimizer states. The compact observations, actions, rewards and physical counts of all eleven native records were checked. One additional native exact repeat matched the complete in-memory payload of the first development start. The records used 493,850 physical steps and 15 recorded commands. Each role performed 256 formal and two synthetic preparation Actor updates. Value had zero updates.

The main fit and native evaluation took 428.693 seconds. Independent audit took 80.797 seconds. The preparation upper bound of 1,200 seconds is counted once, giving a science upper bound of 1,628.693 seconds before the separately reserved postreview. All registered science processes and the helper exited. Input verification found zero SHA or file-stat mismatches across 24,647 dependencies.

## Interpretation and remaining gaps

The experiment demonstrates a deterministic sector 2 capability in this fixed development setting. The training corpus came from the previously unsuccessful PPO study, so its retained stochastic successes supplied usable supervision for this residual learner. T765 changed the learning objective and update budget relative to PPO. Those changes were tested together, so the result alone cannot identify the cause of the PPO failure.

Sector 0 source reproduction failed despite three successful training trajectories in that sector. Cross-direction interference, imperfect action fit and divergence from recorded histories remain possible explanations. This experiment does not distinguish them. Sectors 4 and 6 supplied no successful training data, and T765 gained no safe goals there. Old403 retention, independent map families and independent training runs were unmeasured. The development starts were already exposed, and exact repeats add no independent tasks.

The method and fixed gates are recorded in [the registered contract](../t765/METHOD_CONTRACT.md). Completed outcomes, input integrity, actual cost and independent audit are recorded in [the closure receipt](../t765/POST_FINALIZER_CHECK.json).

The 36 retained original paths were backed up as 33 unique members and three byte-identical aliases. Remote byte and member SHA readback and the remote restore-index readback passed. The initial HTTPS failure and its recovery within the original transport deadline are retained. See [the completed evidence receipt](../t765/EVIDENCE_REMOTE_RECEIPT.json).
