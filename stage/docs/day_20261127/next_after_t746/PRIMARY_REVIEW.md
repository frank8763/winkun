# Broad corrections with finite preservation: conditional feasibility, not a ready successor

2026-11-27; Stage only. At review time T746 is active; its completed native result is not assumed. This review reads only the six requested Stage notes, current Stage status/workspace rules, and the three primary works below. No models/trajectory arrays, experiment imports, forward/gradients/optimizer/native, run-directory scan, existing scientific-file edit, commit or launch. This is a decision note, not an experiment registration.

**Broad residuals can satisfy finite preservation through cancellation rather than tiny individual supports, but only if the chosen finite function space contains a useful compatible correction. Neither a nonempty nullspace nor useful labels are established here. No new trainable method is ready. The sole next decision is to interpret T746's complete audited paired outcome before selecting any successor.** The practical objective permits predeclared reasonable old-task losses; exact old commands are a stricter diagnostic, not a replacement objective.

## What the present evidence identifies

[T743](../t743/VERIFIED_FINDINGS.md) retains old403+source7 at 2,779,660 tensor bytes and improves exposed174 from 77 safe/53 collisions to 82/51; replay50 has 92/43 while losing 23 old tasks and one source. This is a real finite-development tradeoff, not uniform dominance. Changed-layout72 remains 28 safe/28 collisions. [T745](../t745/FINDINGS.md) finds 40/44 common layout failures with no active candidate basis; four change commands and still fail. Inadequate response coverage is observable, not the unique proven cause.

[T746](../t746/PLAN.md) changes only the 184→8 projection to a fixed ridge signature fit using offsets 0, 1, 2, 4; centers/capacity and the 0.49-nearest-old radius rule remain. Its construction audit does not settle native capability. Even a positive result would support this metric intervention under the existing support rule, not establish a broad-support alternative. The prior [design contract](../../review_20261126/NEXT_METHOD_DESIGN_CONTRACT.md), [innovation reassessment](../../review_20261126/INNOVATION_PRIMARY_REASSESSMENT.md) and [route review](../../review_20261126/PRIMARY_ROUTE_REVIEW.md) remain relevant: T674/T678 defeat proxy-to-deployment shortcuts; T716 recovers only 5/18 after actual student prefixes. Successful source actions are not qualified correction labels at arbitrary drifted states.

## Three primary precedents and their limits

| Primary source; actual reading scope | Relevant evidence and boundary |
|---|---|
| [OGD, AISTATS2020](https://proceedings.mlr.press/v108/farajtabar20a/farajtabar20a.pdf), §3, Eqs 7–9, Algorithm 1, Lemma 3.1 | Projects updates away from stored output-gradient directions. The paper explicitly substitutes gradients at the old solution for current gradients using a local approximation, subsamples stored directions, and acknowledges growing memory. Thus nonlinear-network OGD is not an exact finite-command certificate. A projection can remove the entire useful new gradient; a nonzero allowed subspace alone supplies no new-task progress. The paper's overparameterization motivation does not establish Stage's nullity. |
| [GPM, ICLR2021](https://arxiv.org/pdf/2103.09762), §§3–5, §7 capacity discussion, Appendix C.8/Table 7; [official author implementation](https://github.com/sahagobinda/GPM), [main_pmnist.py](https://raw.githubusercontent.com/sahagobinda/GPM/main/main_pmnist.py): `get_representation_matrix`, `update_GPM`, `train_projected`, projector construction | Uses SVD activation subspaces and removes gradient components in their span. Retained rank is an approximation controlled by explained energy; it does not certify every old output. §5 explicitly shrinks the remaining subspace; §7 warns fixed capacity can saturate. Author code samples 300 inputs, stores bases, and materializes layer projectors. AppendixC.8 bounds memory by squared layer-input dimensions. Projection memory is training overhead, not evidence of free representational capacity. |
| [TaSIL, arXiv2205.14812v2](https://arxiv.org/html/2205.14812v2), §§2–4, Assumptions 3.1/3.2, Theorems 3.1/3.2, loss Eq 14; author [bc.py](https://raw.githubusercontent.com/unstable-zeros/TaSIL/main/imitation_learning/bc.py) and [train.py](https://raw.githubusercontent.com/unstable-zeros/TaSIL/main/train.py) | Bounds trajectory deviation using expert incremental input-to-state stability, policy regularity and sufficiently close function/derivative matching. This explains the additional burden between point matching and robust trajectories. Stage has not verified those hypotheses for its augmented physical/carry state, clipping, contact and termination boundaries. The implementation builds expert-rollout data and exposes derivative-loss options; its existence supplies no Stage recovery oracle. |

Author files were read as public `main` text on this date, not imported/executed or pinned as a reproduction snapshot. These three works are a bounded mechanism review, not an exhaustive novelty search.

## The exact algebra and the bill it leaves

The following is elementary linear algebra applied to a **specified frozen** residual dictionary, not a proposed algorithm or a theorem borrowed from OGD. Let `phi(x)` have `m` features and `r(x)=phi(x)^T W` have two command coordinates. Let `A` stack all 81,956 old-query feature rows, `B` stack source rows, and `D` hold desired source residuals. A sufficient raw-output preservation condition is

`A W=0;  W=N C;  B N C=D`,

where columns of `N` span `ker(A)`. The dimension is `m−rank(A)`; source compatibility additionally requires each column of `D` to lie in `range(BN)`. Broad individual functions can cancel on old points without each having tiny support. But `rank(A)=m` leaves only zero raw correction; even positive nullity can leave `BN=0` or inadequate source fit. For the existing tiny-support construction `A=0` by design; that says nothing about the rank after replacing it with broad functions. No such broad dictionary or rank has been established.

**This zero-raw condition is stronger than executed-command equality.** Clip→float32 has command preimage intervals (including saturated regions); nonzero raw changes can preserve commands. Full rank therefore rejects only that zero-raw linear subspace shortcut, not every command-preserving correction, nonlinear representation, or policy allowing reasonable old-success loss. Conversely, a small SVD residual/ridge penalty is not exact preservation: actual arithmetic and complete own-carry command gates remain necessary. Exact old commands with identical initial states/holds and deterministic runtime preserve those finite external histories by induction; they do not protect nearby histories. Cancellation can also have large derivatives between constrained points. TaSIL's stability assumptions cannot be replaced by this identity.

For `m=1737`, storage arithmetic alone gives:

| Object | Float64 bytes; implication |
|---|---|
| Dense 81,956×1737 old design | 1,138,860,576B, before factorization/workspace/independent audit. Streaming may reduce peak storage, not remove processing cost. |
| 1737×1737 Gram/projector |24,137,352B. Gram formation squares conditioning; discarding small singular directions weakens exact constraints. |
| 81,956 old points in 8 dimensions |5,245,184B before indices/coefficients. A runtime old-point kernel/lookup already exceeds the157,684B added component and 2,779,660B total tensor baseline. |

A training-only `N` or projector need not be deployed if its final coefficients compile into the same fixed dictionary; all runtime features/centers/weights still count. Adding old-point basis functions or a runtime projection evaluator changes that accounting. A full old-point dense Gram would be 53,734,287,488B. None is a free escape from fixed capacity. If someone actually proposes a global linear correction in the existing184 features, old-feature rank is a necessary cheap gate for its zero-raw version; it is **not** a justified next experiment or a diagnosis of the 1737 nonlinear kernels.

## One post-T746 decision, with rejection conditions

After T746 science/driver/helper/finalizer have actually stopped and its audits are complete, make **one evidence decision from its locked paired results**, reusing existing reports and response evidence. Do not start another learner or a rank audit by default.

Required evidence is complete old403+source7, new174, layout72 and other24; paired gains/losses/collisions by layout; source-command fidelity; and available counts distinguishing active basis, changed residual and changed executed command. If response counts were not saved/reported, mark them missing; any recomputation needs its own bounded proposal. Do not infer them from terminal scores.

- If the registered layout gate (`safe>28`, `collisions≤28`, complete preservation) passes, T746 supports its particular metric mechanism on that exposed panel. Retain the result and its limitations; it still does not test removal of nearest-old support restrictions.
- If the gate fails, reject this fixed signature-projection configuration. Increased activation without capability gain rejects the claim that response coverage alone is sufficient. Unchanged activation leaves this intervention ineffective. Neither outcome uniquely diagnoses wrong labels or finite capacity; do not rescue it with another offset/radius/seed.
- A claim of wrong correction labels requires evidence at actual candidate histories: valid remaining-horizon recovery or another verified useful continuation. A source label from another history or teacher confidence is insufficient. A claim of structural incompatibility requires an explicitly fixed representation/constraint class and a reproducible infeasibility or capacity result; unsuccessful optimization is insufficient.

**Successor status: NOT_READY unless a single concrete broad parameterization, its total deployment/build/audit cost, and useful correction evidence are supplied.** Any future protocol must separately predeclare acceptable old-task loss/group floors and new-capability/collision criteria; preserving every old query is not mandatory. The missing items are reasons to withhold a trainable-method claim, not an automatic queue of diagnostic launches. No reviewed source or current Stage result establishes a new algorithm, unlimited continual capacity, robust neighborhood protection or journal readiness.
