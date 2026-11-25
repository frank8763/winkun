# T727 complete postmortem and next discriminating experiment

T727 finished2026-11-25 20:11:22 Beijing; all scientific/helper/driver/finalizer processes exited and all five audits passed. Postflight examined1326 source files with SHA verification,236.158s actual, zero model forwards, gradients, optimizer updates or native steps. Originals unchanged. Source hashes and detailed quantities are in stage/runs/t727_postmortem/{RESULT,SOURCE_HASHES}.json and ANALYSIS.json here. No next experiment has been launched.

## What the complete results say

| Test | MC T721 | New-only+KL T724 | Joint T726 | Joint+KL T727 |
|---|---:|---:|---:|---:|
| Old403 safe |299|381|309|366|
| Exposed174 safe |101|75|91|65|
| Exposed174 collisions |56|48|40|58|
| Recovery18 safe |10|6|5|3|
| Other24 safe |12|7|10|9|

B0 is392/403 old and92/174 exposed. T727 gains4 and loses31 exposed starts versus B0; gains4 and loses30 old starts. No useful joint improvement or promotion. KL adds82 old successes in the new-only allocation and57 in the joint allocation, but loses26 exposed successes in each. Changing allocation from24new to12old12new loses10 exposed successes both with and without KL. This is a descriptive allocation-by-KL comparison at one training seed; allocation also halves new exposure, so it cannot isolate that factor independently. The combinations tested have failed; more beta trials are not justified by these data.

## Findings that change the diagnosis

1. The preservation-plasticity tradeoff is real in these runs; strong preservation is not sufficient for acquisition. T725's six saved-point gradient probe found all nonzero cosines positive(.57-.85), maxold:newnorm1.18. Thus severe old-gradient domination was not established. This sparse probe does not rule out all-step conflict or Adam effects; do not announce that those causes were fully disproved.

2. Twelve old and twelve new episodes do not give a fixed50/50 share of pooled suffix decisions. T727's old decision share varies21.7%-59.2%,40.0% overall; T726 varies21.7%-64.5%,39.7% overall. Episode selection, horizon and prefix length affect the observed occupancy measure. This is not automatically a bug or proof that task balancing would improve navigation; true episode-level gradients sum decision contributions.

3. The actual learner objective is discounted potential-shaped return, not literal safe-GOAL probability. Across all training histories the reconstructed terminal return agrees with stored rewards within3.2e-15:

   R_suffix = .03*initial_remaining_distance - .000002*(1-gamma^N)/(1-gamma) + gamma^(N-1)*(GOAL - collision - .5*timeout), gamma=.999966667222216.

   This rewards time/risk tradeoffs differently from the evaluation's binary safe-GOAL count. The synthetic example OBJECTIVE_COUNTEREXAMPLE.json proves these objectives can rank policies oppositely, not that it caused this particular decline. All sampled GOAL endings in the analyzed data were safe: zero positive-GOAL-but-boundary-unsafe examples. Boundary-label mismatch is therefore not an observed explanation for these training histories. Inherited binary-objective descriptions should be corrected in future protocols; raw historical evidence must stay unchanged.

4. Sampled successes are not reliable evidence of deterministic deployment ability. All four policies train with sigma.2 and deploy the clipped float32 mean; sampled commands differ from their mean by about.12-.13 on average in normalized action units. T727's last four blocks produced old44/48, new-original16/24 and new-recovery12/24 safe sampled histories. Its final deterministic recovery is only3/12 on trained IDs and0/6 on validation IDs. MC's corresponding final figures are7/12 and3/6. However those training samples came from changing pre-update policies, not the final checkpoint. This comparison is a warning, not a matched-policy proof of a stochastic-versus-mean gap. An actual frozen-policy test is missing.

5. Regression occurs on trained starts too; blaming only unseen starts or insufficient teacher coverage is inadequate. In deterministic exposed174 trajectories, T727 loses41 starts that MC passed. All41 already have an executed-command difference of at least.01 at the first decision; their median first1cm trajectory divergence is600 native steps. Only1 of these41 ends in collision; the other40 time out. Against jointT726, T727 loses39 successful starts, with24 collisions and15 timeouts; all39 also differ at the first action. Initial native state, scene and goal match. These observations rule out a simple story that every new regression is just a final collision or a reset mismatch. They do not identify a single causal feature or prove that a larger network is needed.

## The next experiment should answer one question first

Freeze the already-audited final MC and T727 checkpoints. On the same fixed18 recovery conditions, compare their audited deterministic results with three predeclared sigma.2 seeds per condition. Produce exact repeats, keep the original B0 prefix/owncarry/native horizon and all collision/boundary checks; no learning, checkpoint/seed/sigma search, teacher switching or model routing. Analyze12training/6validation IDs separately. Primary quantity is each condition's sampled-safe fraction minus its deterministic indicator, with condition-cluster uncertainty; noise repeats are not independent training seeds. Compare both checkpoints so a general sampling effect is not mistaken for a T727-specific effect.

The draft fixes108fresh+108exact=216science/244includingmanagementcmd/max9772968physics; complete full-file bound148239192B plus16MiB metadata <224MiB, and worst3000seconds(50minutes) including preparation/two900main+300audit+60close blocks/postflight. All actual resource/storage/time/source guards and real worker/corruption preflight remain required before registration. See NEXT_FROZEN_PROBE_DRAFT.json. It is prepared only, NOT registered or launched, and does not extend the expired20:00 learning window.

A significant paired gap would locate a deployment-objective mismatch worth addressing; it would NOT make a stochastic rollout count as deterministic learned capability. A null or imprecise gap means that explanation remains unsupported/inconclusive. No further sigma sweep follows. The next learning proposal should then be chosen from the measured failure: e.g. a single learner-target alignment test using the same T727 schedule and KL, preserving all environment reward bytes but deriving MC/Value targets from observed terminal safe-GOAL. Such a test needs an explicit objective/score-measure derivation, finite-horizon toy verification, full four-panel evaluation and a new learning window. It is not authorized or promised by this postmortem. Do not silently change reward, sampling measure, architecture, GRU, sigma and replay weight together.

T698 remains retained. Same-map exposed sets, a single training seed and finite horizons do not support unknown-map generalization, a solved forgetting claim, or algorithmic novelty. This round's progress is narrowing the missing discriminator rather than producing a better retained model.
