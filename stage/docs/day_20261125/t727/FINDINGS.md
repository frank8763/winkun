# T727 joint training plus simultaneous old-policy KL versus B0, MC and midpoint

State COMPLETE; complete True; practical marker False. Same20198 head and frozen body;48formalActor+48ValueAdam, no new capacity.

| Panel | B0 safe | MC safe | replay safe | MC collision | replay collision |
|---|---:|---:|---:|---:|---:|
| old403 | 392 | 299 | 366 | 34 | 26 |
| exposed174 | 92 | 101 | 65 | 56 | 58 |
| recovery18 | None | 10 | 3 | 2 | 3 |
| prospective24 | 8 | 12 | 9 | 10 | 10 |

FixedT722 midpoint comparison (samepanels): {'old403': {'safe': 325, 'collision': 8}, 'exposed174': {'safe': 89, 'collision': 48}, 'recovery18': {'safe': 8, 'collision': 2}, 'prospective24': {'safe': 11, 'collision': 10}}
Every694/MC/B0 original remains unchanged. Old403 baselineB0392; losses relative original403 and B0 must be separated. Recovery18 conditional tests and24now-exposed starts are not unknown-map generalization. Exact repeats do not add independent samples; no training-seed superiority claim. This is plain on-policyjointtraining with reducednew exposure, not a novel forgetting algorithm or guaranteed expert recovery. PerIDgains/losses/collisions/timeouts/boundary overlaps inPAIRED_RESULTS. T698 remains retained; no automatic nextscience.
