# Draft results and discussion — what the complete sequence supports

Working title: **Finite Protection and Limited Transfer of Learned Recovery Skills in Recurrent Navigation**. The title describes the measured scope; it does not assert an original RL algorithm. Numeric anchors and policy identities are in CLAIM_PROVENANCE.json. Method and format qualifications are in METHODS_EVALUATION_DRAFT.md and REPRODUCIBILITY_GUIDE.md. Primary literature and implementation inspection limits are in NOVELTY_AND_FAIR_COMPARISONS.md.

## Results

### Acquiring a skill does not guarantee preserving system behavior

The bounded recovery-head learner obtains safe goals in two of four previously failed fixed conditions [T751]. Both acquisitions remain genuine recorded capabilities of its final checkpoint. The complete follow-up comparison nevertheless rejects broad integration [T752]: on the fixed 18-case panel, the normal system succeeds in 14, the unlearned committed hybrid in 11 and the learned committed hybrid in five. The learned hybrid gains two cases and loses eleven relative to normal, with one collision. Reporting only the two acquisitions would therefore give the opposite impression from the complete paired assessment.

This result separates acquisition from deployment interference. The normal checkpoint remains frozen, so the observed losses cannot by themselves establish destructive modification of its parameters. A composite controller can replace the normal action on an already successful state/history and thereby lose a task even while retaining the original network. We accordingly use *system-level loss of previously successful behavior* for this outcome. A claim about parameter forgetting in a single continually updated network requires a different training and baseline design.

### Finite protected initiation retains measured tasks and selected acquisitions

The later integration restricts initiation using the entire fixed construction corpus rather than selecting only recovery-successful centers. Support is absent on all 111,851 recorded decisions from 529 successful normal histories [T753]. This finite property motivates the nonintervention hypothesis but is not itself a native success measurement. The subsequent complete T754 evaluation preserves all 403 old tasks and seven source tasks. On the exposed 18-case panel, the protected latched actor reaches 16 safe goals with no collisions and loses none of normal's original 14 successes.

A matched instantaneous eligibility mask with the same weights and support preserves old403/source7 but reaches only 14/18. The two difference cases are the same recovery acquisitions. Saved execution shows approximately 18 seconds of recovery under the latch versus 0.6 and 0.4 seconds under the mask. This is evidence for sustained execution on these exposed tasks. It does not make persistence universally preferable, prove safe interruption rules, or establish a new options principle. The later candidate's complete 174-task,72-layout-case and24-other-case panels remain unmeasured.

### Prospective transfer remains local

### Targeted exploration follow-up

The six T763 contacts motivated one controlled follow-up that changed the temporal structure of PPO exploration while preserving the native reward, residual actor size, value-head size, update count and locked development panel. T764 used an AR(1) action residual with a one-second correlation time and the correct conditional likelihood. Its preflight and independent optimizer replay passed. The final panel produced 0/8 safe goals, six collisions, two boundary terminations and two timeouts, compared with T763's 1/8 safe goal, six collisions, one boundary termination and one timeout. The gate required at least three safe goals, at most four collisions and retention of T763's safe case. It failed. T764 recorded five safe training episodes, but the locked deterministic panel remained the acceptance result. The result rejects this single-factor exploration change as sufficient for the observed collision family.

T755 locks a prospective panel before final policy evaluation. Normal succeeds in none of eight new scene/start pairs and the protected actor in two, while each has five collision cases. Both gains occur in sector0 on two related translated layouts; the original-map new starts yield no successes. These observations support limited transfer, with no reduction in collision count.

T761 tests the standalone shared implementation on four newly fixed position/radius-perturbed layouts with new starts. The normal score is0/4 and the shared protected score1/4; both collide on the other three cases. The new safe goal is again sector0, at82.882seconds after19.482seconds of recovery. Before the initial recovery decision317 at63.4seconds, recorded observations, carry and executed actions match the normal prefix. This demonstrates that the actual shared deployment, rather than only an offline sequence replay, realizes one local transfer.

The three collision cases have no original signal or support activation, and their complete state/action/count/carry trajectories match normal. Array-only reconstruction additionally finds zero original-predicate decisions in all three cases, with their closest geometric distance/radius ratios between 10.02 and 10.25. Their failures therefore identify a missing intervention in those observed runs. Under the unchanged predicate, increasing support radii alone cannot change these finite normal trajectories before contact. A roughly tenfold uniform expansion would also invalidate the original zero-support certificate on protected histories, although that fact alone does not prove an actual task loss. No such expansion is performed. They do not establish that the recovery head could have avoided contact if invoked earlier. Separate fixed-lead diagnostics had already failed on five other early-contact cases [T758]. It would be incorrect to infer a successful avoiding skill merely by moving the initiation predicate.

These panels must remain separate. T755 has related translated scenes and same-map starts; T761 has one position/radius generator family with layout and sector coupled. The three reported prospective gains are allsector0 and arise from a single acquired recovery checkpoint, not three independent learning replications. No population confidence interval, independent-world count or general navigation success rate is inferred from their union.

### Exact sharing reduces duplication, with a remaining capacity difference

T760 stores21identical frozen tensors once and evaluates their common encoder/GRU once per decision. On436complete already observed sequences, commands, branch proposals, carry and gate telemetry match the original dual implementation byte for byte. Live and separate independent code paths each check91,759decisions; the latter is an arithmetic reconstruction role, not a new training seed or native sample.

Unique deployed tensor storage decreases from5,567,648 to2,945,672bytes, a47.09%reduction. It remains166,012bytes above the normal model's2,779,660bytes. Whole-actor-step shared/dual timing ratios are0.9083 and0.9008 under the recorded-sequence benchmark. The shared compatibility readout still runs separately in the two branches, so the result is neither total computation deduplication nor a native simulator-speed claim. It is exact engineering factorization, not learned distillation or original fixed-capacity continual learning. T761 supplies the separate small native loader validation; old403/source7 are not rerun under the new executable identity.

### Negative qualifications and unavailable experiments are part of the result

The earlier first-opportunity counterfactual fails to reach the goal [T757]. Five fixed early-contact recovery interventions all contact [T758]. The local action-risk qualification has ten contact outcomes: all six training-qualification labels and all four validation labels are unsafe [T759]. This does not prove global uncontrollability, but it does fail the declared prerequisite for learning an informative local binary action-risk comparison from that fixed dataset. No actor-critic is trained on it, and the dose/timing/seed are not swept to repair the qualification result.

The T761-specific same-shared-capacity latch/mask comparison remains unavailable. T762 never passes preparation because of check-script errors and expiration of its original preparation deadline. It is not registered or launched and consumes zero native physics or optimizer updates. Thus it contributes neither a successful mechanism test nor an algorithm failure. T754's exposed termination contrast cannot be silently promoted to the missing T761 counterfactual. All errors, raw prefixes, checkpoints and original failed records are preserved.

## Discussion

### A finite retention mechanism, not a general forgetting solution

The strongest measured tradeoff is preserved finite old behavior together with a learned skill that transfers to a few related new conditions, while limiting the duplication cost of its deployment. Finite support exclusion can prevent the composite controller from replacing normal actions on its construction histories. It cannot certify that the complement is recoverable, that a neighborhood of those histories remains protected under disturbances, or that new obstacle arrangements will be safely handled.

This distinction explains why preserving the normal function and solving new navigation failures are separate requirements. A gate that never opens would trivially retain normal scores but acquire no capability. A gate that opens broadly can lose existing successes despite frozen normal weights. The positive protected actor occupies an intermediate point on the measured finite panels, but its persistent early-contact failures and sector-specific gains remain substantive limitations.

### Relationship to established approaches

The initiation/policy/termination decomposition and call-and-return execution are standard options concepts. Progress & Compress learns consolidation through distillation and regularization; exact aliasing of identical frozen tensors does not perform that learning. CLEAR trains with new/replayed actor-critic losses and replay-specific cloning; storing histories to construct exclusion support or to verify numerical reproduction is not CLEAR. Recovery RL and SQRL require useful action-risk estimates and recovery/action-support conditions; the fixed all-contact qualification does not provide them. DAgger-style learner-visited-state supervision presupposes a meaningful expert query, which cannot be replaced by a nominal teacher action on an unverified recovery state.

These comparisons bound the claim rather than assign nonexistent baseline scores. The primary review inspected six papers and pinned author code for Option-Critic and Recovery RL. It did not inspect original P&C, CLEAR, SQRL or DAgger implementations; the SQRL comparator inspected inside the Recovery RL repository is explicitly identified as that comparator. We claim no exhaustive survey, faithful baseline reproduction or algorithmic novelty from the present component combination.

### What would change the conclusion

A stronger study would jointly demonstrate additional learned avoiding capability, retention during that acquisition, and prospective transfer across independently defined environment families. It would cross approach sectors with scene instances, retain paired failures and collisions, and include independent acquisition runs. A learned replay/regularization or consolidation baseline must match accessible histories, initial checkpoint, observation/action interface, recurrent handling and the stated interaction/supervision budget. Deployment capacity, trainable capacity, training memory and inference cost must be reported separately.

A same-capacity execution ablation can isolate termination; it cannot substitute for a learned continual-learning baseline. Conversely, a full-network learner with more plasticity is not a fair head-only control without explicit disclosure. Risk-guided learning needs action-dependent labels and calibration for the declared continuation/horizon before steering the actor. Deterministic old trajectories with a placeholder log probability are not automatically valid stochastic off-policy likelihood data. Any future imitation control requires a verified recovery-supervision contract, not just labels emitted by an existing nominal policy.

These are admission requirements for possible future science, not an experiment queue or authority to resume T762. Present evidence remains a limited empirical mechanism result with important negative controls, reduced engineering duplication and clear missing tests. It does not yet support a strong generalization or universal anti-forgetting claim, and no journal acceptance or quartile is inferred from it.
