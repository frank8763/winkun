# Deeper diagnosis: distinguish input loss, learning signal and safe control

User-directed analysis, 2026-11-28. This answers a new diagnostic question rather than repeating the success-neighbor query or launching another method. No policy, encoder, optimizer or simulator was executed. T762 remains expired and T759's qualification remains FAIL.

## New saved measurement: clipping is not the explanation in the measured windows

For all three T761 normal early-contact cases, use the same descriptive rule as the completed coverage query: start at the last recorded decision at least500 native ticks before contact, and inspect the remaining decision-start observations. This reads unchanged trajectories; it does not alter intervention timing. Each window contains six decisions, beginning1.016/1.084/1.042seconds before contact. The original normalizer's typed mean/scale hashes match the T753 prepared receipt.

| T761 case | Maximum absolute normalized coordinate before clipping | Coordinates clipped to ±10 | Changed coordinate transitions erased by clipping |
|---|---:|---:|---:|
| layout1 sector2 | 2.729864 | 0 | 0 |
| layout2 sector4 | 3.191108 | 0 | 0 |
| layout3 sector6 | 4.456266 | 0 | 0 |

There are380/384/568 nonzero coordinate changes between adjacent observations respectively; all survive clipping. No adjacent full normalized input or recorded post-update recurrent carry is identical. Thus **clipping did not erase these measured input changes**. This rules out that specific explanation for these windows. It does not prove that observations contain sufficient collision information, the frozen encoder preserves it, the head can exploit it, or a safe control exists. No activation, Jacobian, representation rank or alternative-action test was performed.

The [machine-readable receipt](REPRESENTATION_LIMITS_SAVED.json) binds original record/protocol/codec hashes; [the array-only script](inspect_saved_representation_limits.py) reproduces the calculation within its original bounded phase. Final after-contact observations are excluded. This is not a new full native audit or an independent evaluation sample.

## Correct two overly strong routes to a diagnosis

**The prior neighbor search used initiation-gate features, not the exact learned-head input.** The T753 gate concatenates **pre-update**64carry and normalized120 observation. T751's `pack` in [t751_learning.py](../../../experiments/t751_committed_recovery_rl/t751_learning.py) runs the encoder/GRU on the current observation and concatenates the resulting **post-update**64carry with that observation for `replay_head`. The saved success query remains correct for the metric it declared. Its0exact matches cannot establish inadequate head capacity, inadequate encoder representation or impossible transfer. This distinction does not require rerunning that query or a policy forward.

**Lack of successful demonstrations is not a general bar to RL.** Direct on-policy score learning can use its own sampled trajectories without exact historical state matches or a demonstrated expert. It still needs a declared return, correct behavior likelihoods, exploration support and enough informative samples. A successful source action is not automatically a correct label at a different failure state; that rejects a shortcut, not all imitation or all direct learning. The focused [primary-source review](ONPOLICY_SIGNAL_PREREQUISITES.md) establishes the distinction using Sutton et al.1999 and the actual T751 source.

For a success-only return, an all-zero batch has zero unbaselined score signal; equal-return peers have zero return difference. This is a property of that estimator and sample, not proof that the task has zero gradient everywhere. T751's progress/occupancy term can vary even when both peers fail. Its objective is a surrogate for native success; an estimator can target that surrogate correctly while the surrogate rewards behavior that fails the native task. Neither adding a critic nor opening more parameters resolves a mismatched objective by itself.

## Updated causal diagnosis

| Layer | Actual evidence | Consequence for the next decision |
|---|---|---|
| Input clipping | No clipping or erased adjacent changes in these three final windows | Do not change normalizer bounds on this evidence. Other windows and encoder sufficiency remain untested. |
| Head/representation capacity | Gate-feature distances and varying carries; no head-capacity/rank test | Do not conclude full-backbone learning is necessary or head-only learning sufficient. Both remain hypotheses. |
| Learning signal | T759 binary labels all1; pairwise contact delays differ and reverse direction; T751 uses an explicit surrogate | A new acquisition proposal must explain its actual signal and endpoint relation. Replacing FAIL labels post hoc with delay does not qualify the old risk learner. |
| Available control | Different commands change failure timing; five frozen recovery continuations and ten small one-hold branches all contact | There is local sensitivity, but no demonstrated avoiding correction in these tests. Do not infer global unavoidability or that earlier triggering would succeed. |
| Integration/retention | Broad T752 takeover loses behavior; finite support and persistence preserve tested assets; T761 gain remainssector0 | Test skill acquisition separately from routing and preservation. A bigger gate cannot supply the missing skill. |

## A sharper next-learning contract, still not an admitted experiment

The acquisition question should be: **can a directly acting learner produce more native safe GOALs across approach directions, with all contacts/boundaries/timeouts and normal-safe losses retained?** It must not reduce to predicting which failed branch contacts later.

Before any implementation/launch decision, a proposal must give a concrete declared sampling process and objective whose current-policy returns can provide useful contrast. If it uses shaping or auxiliary progress, distinguish its intended learning signal from the final native endpoint and specify how reward exploitation would be detected. If it uses a critic, independently qualify its action ranking under the actual continuation and support. If it uses demonstrations, qualify their actual closed-loop usefulness without pretending nearest-feature labels are observed counterfactual outcomes. Historical T759 branches cannot be relabeled as on-policy acquisition data.

Only after the signal/data argument is viable should the design choose head-only versus wider plasticity and match the comparison's adaptable parameters, memory, interactions and total compute. Evaluate the learned acquisition policy before attributing gains to a protected router. Use independently locked evaluation families/sectors and learning runs; existing panels are consumed. A failed signal/cost/qualification contract ends that proposal without a dose/time/radius/seed rescue queue.

This is a decision ordering, not an implemented or novel algorithm. In particular it does **not** reopen T751's consumed learner, T759's rejected critic, or T762's expired preparation. There is no new registered unit or scientific admission. Existing root/campaign/follow-up/learning-mechanism/storage limits and Sunday cutoffs remain unchanged. Both restart controls were previously reported stopped; no future launch may assume they are active. The outstanding scientific measurements cannot be supplied by further prose alone.
