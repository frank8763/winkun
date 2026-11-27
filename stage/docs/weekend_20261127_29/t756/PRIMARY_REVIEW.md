# T756 primary review: initiation coverage versus fixed-skill capability

2026-11-27; **text-only review, not registration or launch**. Apply the restarted weekend authorization with the prior Sunday 2026-11-29 Beijing 07:30 learning/08:15 native/09:00 all-stop cutoffs and every earlier action deadline. No increased disk/resources, new seeds, radius search, model changes, or automatic training are proposed here.

## Evidence and question

The frozen system is T743 normal plus T751 learned recovery, with protected-support initiation and recovery latched to original native termination. T754 retained old403+source7 and achieved exposed18=16 versus normal14, with zero collisions; stepwise masking retained14. Protection used 529 exposed normal-success histories. T755 subsequently achieved normal0/candidate2 on eight prospective cases; both had five collisions. Only sector0 under the two new translated layouts activated and recovered; the other six had no recovery activation. These are finite, correlated results, not broad safety/generalization or original single-model capacity evidence. [T754 verified review](../t754/VERIFIED_FINAL_REVIEW.md), [T755 verified findings](../t755/VERIFIED_FINDINGS.md).

**Inference:** inactivity explains why those six executions receive no recovery benefit, but does not identify which gate conjunct excludes entry or whether the fixed recovery could succeed from any excluded state. Neither support distance nor a stalled normal trajectory is a recovery-success label. T756 should first resolve the observable exclusion chronology using saved records; only a separately admitted intervention can test a missing suffix.

## Primary literature and author implementation

Sources checked 2026-11-27; selected sections/code below were read, not merely abstracts. This is a targeted review, not an exhaustive novelty search.

| Source and inspected scope | Implication and counterevidence |
|---|---|
| Sutton, Precup & Singh (1999), §2, [original options paper](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf) | Initiation set, internal policy and termination are separate components. A useful option can have poor invocation coverage. Commitment is standard option semantics, with no implied safety theorem. |
| Thananjeyan et al., *Recovery RL*, arXiv:2010.15920v2, §§IV-A/B/D and VIII-A/B, [paper](https://arxiv.org/html/2010.15920) | Learned risk predicts future constraint violations and selects recovery per step. The safety reasoning requires a correct risk estimate and recovery that reduces risk. Its state-value variant can react later than action-risk selection. This supports examining trigger timing, but Stage's exclusion balls are neither risk probabilities nor verified recovery sets. The supplementary stationary-dynamics discussion is conditional, not a general deployment guarantee. |
| Ross, Gordon & Bagnell (2011), §§2–3/Algorithm3.1, [DAgger paper](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) | Learner-induced distributions differ from expert demonstrations; DAgger queries the expert on visited states. Selecting whichever of two imperfect policies happened to succeed on a finite case is not such an expert. A successful suffix does not certify every constituent action as optimal or uniquely safe. |
| Jiang & Li (2016), §§3.2–3.3/4–5, [sequential off-policy evaluation paper](https://proceedings.mlr.press/v48/jiang16.pdf) | Importance ratios compare target and behavior action probabilities; target selection and evaluation data must be separated for the stated unbiasedness argument. Deterministic normal logs do not supply outcomes for unexecuted recovery actions. Model-free replay cannot manufacture those outcomes; a simulator branch is new intervention evidence, not log-only OPE. |

The [Recovery RL author repository](https://github.com/abalakrishna123/recovery-rl) identifies its paper implementation; inspected `master` resolved to **084c968538850e82776564e07b9dcdffca369936** (commit date 2023-07-31). [Pinned experiment.py](https://github.com/abalakrishna123/recovery-rl/blob/084c968538850e82776564e07b9dcdffca369936/recovery_rl/experiment.py), lines508–535/391–415, contains these exact small snippets:

```python
if critic_val > self.exp_cfg.eps_safe:
next_state, reward, done, info = self.env.step(real_action)
self.memory.push(state, action, reward, next_state, mask)
```

They distinguish threshold selection, executed action, and task-buffer proposed-action relabeling. The recovery buffer instead stores executed actions. The paper justifies relabeling through the **modified composite dynamics**, not as a claim that an unexecuted action produced that transition in the original environment. Do not import it as Stage expert labels. The repository's model-based MPC variants are outside this task; no author code was copied, installed or run. [MIT license](https://github.com/abalakrishna123/recovery-rl/blob/084c968538850e82776564e07b9dcdffca369936/LICENSE).

## T756 offline diagnosis contract

Use all eight T755 normal histories and the saved candidate histories, retaining the two gains and all six failures. Use exposed T754 cases only as explicitly exposed comparators. On each complete **causal normal prefix**, distinguish:

- Original entry predicate false; support false; both individually true but at different decisions; actual conjunction true; already latched; or missing/invalid telemetry.
- First original-predicate opportunity, first support entry, first simultaneous admissible entry, and first registered collision/boundary/terminal event. Report event ordering at native substep resolution where saved, otherwise report the sampling limit.
- Fixed per-center signed support margins and closest decision, using the exact stored pre-observation normal carry/current-observation convention and executable strict comparison. A small distance is descriptive, not permission to widen support. Retain all three centers and current radii.
- Whether candidate and normal shared physical/controller prefixes agree until first entry. After entry, normal features describe the normal counterfactual history; they cannot be spliced into the changed candidate's later gate decisions or recurrent state.

Report denominators per case and the three conjunct categories, not only total activations or pooled nearest distances. A ready original predicate rejected solely by support **before** violation is evidence of support exclusion; it is not proof of recoverability. No original-predicate opportunity before failure implicates timing/predicate coverage, but does not prove the state was irrecoverable. Missing carry, source identity, complete prefix or substep evidence remains unknown. Do not reconstruct absent evidence silently or relax thresholds to make a category positive. This note does not perform that audit.

## At most one subsequent bounded counterfactual diagnostic

Only if T756 finds valid, pre-violation original-predicate opportunities in the six inactive T755 failures, propose a separately registered zero-learning test. Fix **every eligible case** and exactly its **first** such decision before outcomes; do not choose the nearest center, best-looking state, successful switch time, or additional seed. Bypass only support at that one decision, keep both policies/adapters fixed, and latch recovery to the original native terminal condition with the **original remaining horizon**. Cases without an eligible decision remain reported, not replaced.

Restore full native integration state, both policies' own causally accumulated recurrent carries, history/normalization/action-hold bookkeeping and relevant RNG state. A pose or normal carry alone is insufficient. Require an exact normal-suffix control from that same prefix; failed restoration is engineering-censored, not a navigation result. Charge every prefix reconstruction, control, intervention and exact audit to concrete worst-case physics/commands/time/storage before admission. If this cannot fit the unchanged caps/deadlines, stop with offline findings. No launch is authorized by this note.

| Intervention result | What it establishes | What remains unproved |
|---|---|---|
| Safe GOAL where matched normal fails | Fixed recovery can solve this exact prefix; deployed support blocked this particular useful invocation. | A deployable selector, safe neighboring states, earlier/later invocation, statistical transfer. |
| Collision/timeout/boundary failure | Fixed recovery fails at this prespecified prefix under this contract. | Global skill incapacity, geometric impossibility, or that no other switch time could work. |
| All normal suffixes reproduce but no recovery benefit | No benefit from this one bounded timing choice. | That widening support is safe, or that further search is justified. |

A hindsight maximum over many switch times uses future outcomes unavailable at deployment and benefits from selection. Even a single successful forced switch is an existence witness, not an executable safe rule. Any later causal selector would need its own frozen evaluation on unexposed trajectories, including false-positive invocations on normal-safe cases. No such selector or training is proposed now. Keep diagnostic branches labeled as interventions; do not call them on-policy T754 data, independent held-out evaluation, or an expert dataset. Future imitation would require a new supervision/coverage contract; policy-gradient use would additionally require the actual behavior distribution and valid likelihood semantics.

## Provenance limits

This review read repository governance/context/migration summaries, current RESEARCH_STATUS, existing T753/T755 primary notes, and T754/T755 verified text findings. It did **not** open trajectory arrays, load models/native libraries, audit tensors/optimizers, step physics, verify recorded hashes afresh, change geometry, or conduct T756 science. Source claims about Stage outcomes rely on those cited completed reports, not a new independent result audit. Original Stage history remains limited to the previously available recent turns of ten visible chats; no claim of reading all ChatGPT history or Phase research. External PDF/HTML extraction and selected author source were inspected; an initial author `main.py` URL was absent, then the repository's actual `experiment.py` was inspected. No full author experiment reproduction or code import occurred. Only this Markdown file is written by this review.
