# Primary literature review for consequence-conditioned retention memory

**Date:** 2026-12-04  
**Scope:** continual reinforcement learning, selective replay, policy-improvement feedback, and closed-loop safety or constraint enforcement relevant to the proposed recurrent-PPO navigation method.

This review uses the primary paper, proceedings, or author-hosted preprint for each claim. It is a comparison against the sources listed below, not a proof that no other paper has a related component. The current retention-memory trial is partial and does not establish an arm ranking or method effectiveness. The proposed mechanism remains a hypothesis until the registered U/G/C comparisons and held-out navigation evaluation are complete.

## Proposed method under review

The candidate method is a **consequence-conditioned, conflict-aware replay controller with a post-Adam executable-action audit** for recurrent PPO navigation.

For each retained historical prefix, the memory record contains the observation prefix, recurrent-carry reconstruction contract, executed action sequence, terminal outcome, and a verified intervention window. Replay weight uses two signals.

1. A **closed-loop consequence signal** measures whether replaying or retaining the prefix changes the terminal outcome under the current policy.
2. A **gradient-conflict signal** measures whether the prefix gradient opposes the current-task PPO gradient.

After PPO clipping and Adam, the controller records the command sequence that would actually be sent to the simulator or actuator. It accepts, rejects, or rolls back the update when the retained prefix loses its declared action margin or the replay gate is violated. Uniform replay, conflict-only replay, consequence-only replay, and the combined controller must remain separate ablations.

The phrase **post-Adam executable-action audit** means an acceptance check on the post-optimizer policy's executable command sequence. It does not mean a runtime shield that silently changes actions during deployment.

## Primary sources

### Policy Consolidation for Continual Reinforcement Learning

**Source:** Kaplanis, Shanahan, and Clopath, *Policy Consolidation for Continual Reinforcement Learning*, ICML 2019, [PMLR paper and PDF](https://proceedings.mlr.press/v97/kaplanis19a.html).

**What it establishes.** Policy Consolidation (PC) uses a cascade of hidden policy networks that retain policies at multiple timescales. The current policy is regularized toward this policy history, using a policy-level formulation that combines ideas from PPO and knowledge distillation. The paper evaluates task-agnostic continual control under changing data distributions and reports reduced forgetting relative to its baselines.

**Relevance and boundary.** PC is a strong retention baseline because it protects historical behavior through multi-timescale policy regularization. Its retention object is a policy cascade, rather than a replay item labelled by a verified closed-loop terminal consequence. The paper does not define a per-prefix consequence score, a current-task-versus-memory gradient-conflict gate, or an acceptance test on the final executable commands produced after an optimizer step.

**Concrete gap for the proposed method.** A fair comparison should test whether consequence and conflict signals add value beyond PC-style policy regularization. Any claim that the proposed controller is new must therefore include PC or an equivalent policy-distillation/consolidation baseline and report the same held-out navigation tasks, not only replay-loss curves.

### Replay-enhanced Continual Reinforcement Learning (RECALL)

**Source:** Zhang et al., *Replay-enhanced Continual Reinforcement Learning*, Transactions on Machine Learning Research 2023, [OpenReview full paper](https://openreview.net/forum?id=91hfMEUukm), [arXiv record](https://arxiv.org/abs/2311.11557).

**What it establishes.** RECALL addresses two failure modes of replay in continual RL. Reward-scale differences can reduce plasticity on a new task, and replayed old-task data can become off-policy as the current policy changes. Its method combines adaptive normalization of approximate targets, implemented with PopArt-style normalization, and policy distillation on old-task data. The experiments use SAC on Continual World and compare against replay and continual-learning baselines.

**Relevance and boundary.** RECALL separates target-scale normalization from policy-distillation stability. It shows that storing old data alone does not specify how old and new objectives should be balanced. It does not select replay by verified navigation consequences, does not use a gradient-conflict signal between a retained prefix and the current PPO batch, and does not reject an update after Adam based on its resulting actuator commands.

**Concrete gap for the proposed method.** The proposed controller must show a gain over a replay-plus-distillation baseline under equal memory bytes and optimizer state. Otherwise, an observed retention improvement could be ordinary distillation or target normalization rather than consequence-conditioned replay.

### Experience Replay for Continual Learning (CLEAR)

**Source:** Rolnick et al., *Experience Replay for Continual Learning*, NeurIPS 2019, [NeurIPS primary paper](https://proceedings.neurips.cc/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html).

**What it establishes.** CLEAR mixes on-policy learning from new experience with off-policy learning and behavioral cloning from replay. It targets the stability-plasticity trade-off without requiring task identities or explicit task boundaries, and reports reduced catastrophic forgetting in multi-task reinforcement-learning settings.

**Relevance and boundary.** CLEAR is a foundational replay-plus-policy-matching baseline. It uses replay and behavioral cloning to stabilize learning, but its replay selection is not based on a verified closed-loop consequence of a retained prefix. It does not use a current-task gradient-conflict gate or a post-Adam executable-command acceptance rule.

**Concrete gap for the proposed method.** The proposed controller should compare against replay with behavioral cloning or an equivalent policy-distillation baseline under equal data and optimizer budgets. A result against uniform replay alone would not separate consequence conditioning from the established stability effect of replayed policy targets.

### The Effectiveness of World Models for Continual Reinforcement Learning (Continual-Dreamer)

**Source:** Kessler et al., *The Effectiveness of World Models for Continual Reinforcement Learning*, CoLLAs 2023, [PMLR paper and PDF](https://proceedings.mlr.press/v232/kessler23a.html).

**What it establishes.** The paper systematically studies selective experience replay, model choices, forgetting, transfer, and continual exploration with a learned world model. Its Continual-Dreamer configuration is task-agnostic, uses the world model for exploration, and reports strong sample efficiency on MiniGrid and MiniHack benchmarks.

**Relevance and boundary.** This is evidence that replay selection and imagined experience can be important in continual RL, and it supplies a relevant world-model baseline. The memory and selection decisions are made within a model-based continual-learning pipeline. The paper does not provide a recurrent-PPO navigation contract whose replay items carry verified terminal consequences, nor does it use a post-optimizer executable-action audit for accepting a parameter update.

**Concrete gap for the proposed method.** The proposed work should state whether its consequence labels are generated only from real closed-loop rollouts or also from a learned model. If a model is used, model-error calibration and real-rollout confirmation are necessary before claiming a safety or retention advantage. A comparison against selective replay with a world model would clarify whether the contribution is the consequence contract or simply more accurate experience selection.

### Continual Reinforcement Learning with Multi-Timescale Replay

**Source:** Kaplanis, Clopath, and Shanahan, *Continual Reinforcement Learning with Multi-Timescale Replay*, [primary arXiv paper](https://arxiv.org/abs/2004.07530).

**What it establishes.** Multi-timescale Replay (MTR) organizes experiences in a cascade of buffers operating at different timescales. The design targets the trade-off between adaptation to new data and retention of old knowledge under continuously changing environments, with experiments in continuous control and an invariant-risk-minimization variant.

**Relevance and boundary.** MTR is an important memory-allocation baseline because it changes *when* old transitions are retained without requiring task boundaries. It does not use outcome-conditioned prefix labels, gradient conflict with the current update, or post-Adam command verification.

**Concrete gap for the proposed method.** Consequence-conditioned replay should be compared with an age or timescale-matched MTR schedule. Otherwise, a result may reflect recency allocation rather than the proposed consequence signal.

### Generalizable Episodic Memory for Deep Reinforcement Learning

**Source:** Hu et al., *Generalizable Episodic Memory for Deep Reinforcement Learning*, ICML 2021, [PMLR paper and PDF](https://proceedings.mlr.press/v139/hu21d.html).

**What it establishes.** GEM uses a non-parametric episodic memory to retrieve successful strategies, organizes state-action values for generalization across trajectories, and uses a double estimator to reduce overestimation during value propagation. It demonstrates gains on continuous-control tasks.

**Relevance and boundary.** GEM shows that episodic memory can support rapid reuse of successful behavior. Its retrieval and value-propagation mechanism is different from a replay controller that measures whether a historical prefix changes a current closed-loop terminal result. It does not provide a gradient-conflict gate or an optimizer-step command audit.

**Concrete gap for the proposed method.** A successful-prefix memory baseline should be included, with the same prefix storage and task budget. The proposed contribution is only distinguishable if consequence and conflict weighting improve retention or safety beyond retrieving high-return episodes.

### Policy Improvement-Guided Replay and CoLiR

**Source:** Luo et al., *Policy Improvement-Guided Replay for Continual Reinforcement Learning*, [primary arXiv preprint, arXiv:2611.25989](https://arxiv.org/abs/2611.25989).

**What it establishes.** The paper introduces Contrastive Likelihood Replay (CoLiR) for continual vision-language post-training. It ranks historical prompts by a contrastive score combining likelihood gains on correct responses under the final task policy with likelihood reductions on incorrect responses under the initial task policy. The paper relates this score to policy improvement under stated distributional assumptions, retains a capacity-limited top-B prompt set at task boundaries, and samples retained prompts during subsequent training with replay-specific KL regularization.

**Relevance and boundary.** CoLiR is the closest reviewed source on replay selection guided by policy improvement rather than only stability or recency. Its score is a cross-policy likelihood proxy over prompt-response groups. It does not measure a continuous-navigation prefix's actual terminal consequence, does not combine this signal with a per-prefix gradient-conflict test for recurrent PPO, and does not audit the post-Adam command sequence that would be executed by the controller. Its experiments target Qwen3-VL tasks, so direct transfer to continuous-action navigation is not established.

**Concrete gap for the proposed method.** The proposed method should distinguish a true closed-loop consequence label from a likelihood or advantage proxy. CoLiR is an essential adjacent baseline or conceptual comparator, but a claim of originality must specify the domain shift and test whether consequence labels add information beyond policy-likelihood improvement scores.

### Policy Improvement Reinforcement Learning (PIRL) and Policy Improvement Policy Optimization (PIPO)

**Source:** Wang et al., *Policy Improvement Reinforcement Learning*, [primary arXiv preprint, arXiv:2604.00860](https://arxiv.org/abs/2604.00860).

**What it establishes.** PIRL defines an inter-iteration policy-improvement objective. PIPO adds retrospective verification by comparing the current policy against a sliding-window historical performance anchor and then reinforcing or suppressing the preceding update according to measured improvement. The paper presents an expectation-level alignment argument and evaluates the framework in language-model policy optimization settings.

**Relevance and boundary.** PIPO establishes that a policy optimizer can be made closed loop by measuring whether an earlier update improved an external performance signal. This is directly relevant to the proposed post-update acceptance idea. The reviewed source uses task-level or batch-level performance feedback. It does not select replay prefixes by verified navigation consequences, does not use a retained-prefix/current-task gradient-conflict decomposition, and does not validate the exact low-level command sequence after Adam.

**Concrete gap for the proposed method.** The proposed controller must explain why a prefix-level terminal-consequence audit is more informative than a global sliding-window score. It should report both signals where possible, because otherwise the method may be a navigation-specific implementation of PIPO-style retrospective feedback rather than a distinct replay contribution.

## Closed-loop safety and constraint-update sources

### Constrained Policy Optimization (CPO)

**Source:** Achiam et al., *Constrained Policy Optimization*, ICML 2017, [PMLR paper and PDF](https://proceedings.mlr.press/v70/achiam17a.html).

**What it establishes.** CPO performs policy search for constrained Markov decision processes with a trust-region-style update and derives guarantees for near-constraint satisfaction at each iteration. It relates policy-return changes to divergence between policies and evaluates constrained continuous-control tasks.

**Relevance and boundary.** CPO shows how safety can be made an explicit update constraint rather than only a reward penalty. Its constraint is an expected discounted cost over trajectories. It does not define replay-item consequence labels or require an audit of each final executable command sequence after Adam. The guarantee is also not the same as a per-prefix, per-command navigation safety certificate.

**Concrete gap for the proposed method.** The proposed controller needs a CPO-style constraint baseline or a clear reason why its executable-action margin is a different object. Report expected cost, terminal failures, and command-margin violations separately so that an action audit is not presented as a stronger guarantee than the evidence supports.

### Recovery RL

**Source:** Thananjeyan et al., *Recovery RL: Safe Reinforcement Learning with Learned Recovery Zones*, IEEE Robotics and Automation Letters 2021, [IEEE record](https://doi.org/10.1109/LRA.2021.3070252), [primary arXiv paper](https://arxiv.org/abs/2010.15920).

**What it establishes.** Recovery RL learns constraint-violating zones from offline data and separates a task policy from a recovery policy. At runtime, it switches to recovery behavior when a learned risk critic predicts a likely violation. The paper evaluates simulation domains and physical robotic tasks.

**Relevance and boundary.** Recovery RL is a strong adjacent safety design because it connects learned risk to a closed-loop action decision. It intervenes during execution, while the proposed post-Adam audit evaluates whether a training update should be accepted before deployment. Recovery RL does not use the risk event to select historical replay prefixes by gradient conflict, and its task/recovery composition is not an optimizer rollback contract.

**Concrete gap for the proposed method.** The proposed work should compare update rejection against a runtime recovery or shield baseline. If the audit only prevents command-margin failures in a training replay contract but does not reduce real closed-loop violations, it should be described as an engineering check rather than a safety-method advance.

### Safe Reinforcement Learning via Shielding and Online Shielding

**Sources:** Alshiekh et al., *Safe Reinforcement Learning via Shielding*, AAAI 2018, [AAAI primary paper](https://ojs.aaai.org/index.php/AAAI/article/view/11797), [arXiv](https://arxiv.org/abs/1708.08611); Könighofer et al., *Online Shielding for Reinforcement Learning*, [primary arXiv paper](https://arxiv.org/abs/2212.01861), [journal version](https://doi.org/10.1007/s11334-022-00480-4).

**What they establish.** Shielding synthesizes or computes a monitor that checks proposed actions against a safety specification and blocks or corrects actions that would violate it. Online Shielding computes safety information during execution for a finite lookahead and decides whether to block an action. These works make the distinction between policy learning and an external action-enforcement component explicit.

**Relevance and boundary.** A shield is a runtime intervention. The proposed audit is a training-update acceptance contract that records the unmodified post-Adam executable sequence and can reject the update. A shield can keep a deployed action safe while hiding whether the underlying policy update retained the historical skill. Conversely, an audit can reject a bad update without guaranteeing safety under all future states.

**Concrete gap for the proposed method.** The proposed paper must report whether commands are audited before any runtime correction and whether the audited sequence is exactly the sequence used for physics. Compare three cases separately: no audit, post-Adam audit with rollback, and runtime shield or recovery. This prevents an action-correction baseline from being mistaken for evidence that consequence-conditioned replay improved the policy.

### Safe Exploration in Continuous Action Spaces

**Source:** Dalal et al., *Safe Exploration in Continuous Action Spaces*, [primary arXiv paper](https://arxiv.org/abs/1801.08757).

**What it establishes.** The method adds an analytically computed safety layer that minimally corrects continuous actions using a learned model or constraint information. The paper targets physical-system constraints and reports zero violations in its representative experiments.

**Relevance and boundary.** This is another action-level correction mechanism. It operates on an action at execution time and does not inspect the optimizer's final command sequence as a condition for retaining a replay update. It therefore provides a relevant baseline for command correction, not evidence that post-Adam auditing is already established.

**Concrete gap for the proposed method.** Any claimed action-margin novelty should be stated narrowly as a training-side audit and acceptance rule. It should not be described as a replacement for an execution-time safety layer unless the experiments test that stronger claim.

## Synthesis of the originality gap

Across the reviewed primary sources, the components are established separately.

- Policy Consolidation, RECALL, MTR, Continual-Dreamer, and GEM address retention through policy regularization, replay, world-model experience, or episodic retrieval.
- CoLiR and PIPO use policy-improvement information or retrospective performance feedback to guide replay or updates, but their signals are likelihood- or task-level and are not the proposed continuous-navigation consequence contract.
- CPO, Recovery RL, shielding, and continuous-action safety layers enforce constraints through expected-cost updates, recovery switching, or runtime action correction. They do not use the proposed replay-prefix consequence and gradient-conflict rule, followed by a post-Adam executable-sequence acceptance test.

The **concrete gap to test** is therefore the joint contract:

> For recurrent PPO navigation, select or weight a historical prefix using a verified closed-loop terminal consequence and its gradient conflict with the current task, then accept or roll back the post-Adam update only after checking the exact executable command sequence against the retained-prefix margin.

This is a scoped literature gap, not a novelty guarantee. A credible originality claim requires at least the following controls.

1. Uniform replay, gradient-conflict-only replay, consequence-only replay, the combined controller, and a strong policy-distillation or PC/RECALL-style baseline must use identical replay bytes, PPO data, optimizer state, update count, and task seeds.
2. The post-Adam audit must be disabled in an explicit ablation. A runtime shield or recovery policy must be a separate comparison, since it changes execution rather than update acceptance.
3. Consequence labels must be generated from the declared closed-loop contract, with held-out tasks unable to contribute labels. Any learned-world-model labels require real-rollout confirmation and error accounting.
4. Report terminal success, collision or safety violations, retained-prefix action margins, rejected or rolled-back updates, and task-wise forgetting. A single aggregate return cannot establish that the replay controller preserved executable behavior.
5. Use multiple seeds and task-family separation. The current partial trial cannot support effectiveness or arm ranking, and it must remain separate from any corrected continuation.

## Primary-source index

- [Policy Consolidation, PMLR](https://proceedings.mlr.press/v97/kaplanis19a.html)
- [RECALL, OpenReview](https://openreview.net/forum?id=91hfMEUukm)
- [CLEAR, NeurIPS](https://proceedings.neurips.cc/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html)
- [Continual-Dreamer, PMLR](https://proceedings.mlr.press/v232/kessler23a.html)
- [Multi-Timescale Replay, arXiv](https://arxiv.org/abs/2004.07530)
- [Generalizable Episodic Memory, PMLR](https://proceedings.mlr.press/v139/hu21d.html)
- [CoLiR, arXiv](https://arxiv.org/abs/2611.25989)
- [PIRL/PIPO, arXiv](https://arxiv.org/abs/2604.00860)
- [Constrained Policy Optimization, PMLR](https://proceedings.mlr.press/v70/achiam17a.html)
- [Recovery RL, IEEE RA-L](https://doi.org/10.1109/LRA.2021.3070252)
- [Safe Reinforcement Learning via Shielding, AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/11797)
- [Online Shielding for RL, journal version](https://doi.org/10.1007/s11334-022-00480-4)
- [Safe Exploration in Continuous Action Spaces, arXiv](https://arxiv.org/abs/1801.08757)
