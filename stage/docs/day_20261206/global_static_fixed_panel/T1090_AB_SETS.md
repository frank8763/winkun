# Independent A/B paired audit for T1090

## Scope

This note records a post hoc read-only audit of the frozen T1090 supplement and the archived score and prediction records. It tests whether a single pedestrian factor changes the qualifying intervention between paired starts. It does not retrain a model, fit a new head, rerun the simulator, resample cases, or issue actions.

A changes the two pedestrian speeds while lateral positions stay fixed. B changes the two lateral positions while speeds stay fixed. Each study contains 192 starts from 48 layout families. The one-factor analysis has 192 pairs and excludes 96 diagonal pairs in which both pedestrians change. A contains 567 arrivals and 9 collisions. B contains 576 arrivals and no collisions. A branch qualifies when it arrives and its minimum clearance is at least 50 mm.

The direct, sorted, and split columns are the three stored prediction rules. A sign is scored only when the prefix clearance is at least 50 mm and the measured absolute risk difference is at least 0.01. A prediction with absolute value at most 10^-12 is a tie and receives no credit. The counts below are pair counts. They are descriptive and do not define a policy accuracy.

## Main paired results

| Study and varied factor | Reversing pairs | Layouts | Direct | Sorted | Split | Same-direction pairs | Direct | Sorted | Split |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A speed | 71 | 38 | 48 | 50 | 68 | 104 | 82 | 83 | 100 |
| B lateral position | 29 | 17 | 11 | 11 | 28 | 145 | 104 | 107 | 140 |

The reverse counts for A use 120 distinct starts and the same-direction counts use 156. The corresponding B counts use 46 and 166 starts. Pair endpoints share the surrounding layout family and the unchanged factor.

No one-factor pair had a qualifying-set switch in which the smaller intervention was the only qualifying intervention at one endpoint and the larger intervention was the only qualifying intervention at the other endpoint. This is the strict two-intervention switch definition. The three-arm definition also had no primary switch.

A had 10 starts where only the smaller intervention qualified and 20 where only the larger intervention qualified. The split rule ranked all 10 smaller-only starts and all 20 larger-only starts correctly. B had 10 smaller-only starts and 16 larger-only starts. The split rule ranked 9 of 10 smaller-only starts and all 16 larger-only starts. These strata contain few starts and include cases where the nominal branch also qualified. They should not be interpreted as collision-rate estimates.

## Excluded diagonal cases

The diagonal pairs are retained as an audit of the factor layout and are excluded from the main claim. A has one two-arm and three-arm diagonal switch at L00 to L03. Both pedestrian speeds change, so this is not a single-person speed test. B has one three-arm diagonal switch at L168 to L171. Both pedestrian lateral positions change, so it is not a single-person lateral test. Neither diagonal provides an accepted one-factor result.

The figure shows the pair structure and the qualifying-arm masks. The diagonal examples are displayed separately so they cannot be confused with the primary analysis.

![A/B paired qualification masks](T1090_AB_SETS.png)

[Vector figure](T1090_AB_SETS.svg) · [Frozen S1](submission_T1090/Supplement_S1.zip) · [Checking script](../../../experiments/t817_direction_control/t1090_ab_sets.py) · [Expected output](../../../runs/t817_direction_control/t1090_ab_sets/summary.json)

## Relation to earlier materials

The four earlier C–F studies contain 768 single-factor intervention pairs and are reported separately in [T1090_CF_SWITCHES.md](T1090_CF_SWITCHES.md). The sustained H1 and H2 intervention cases in [T1090_BOUND_CASES.md](T1090_BOUND_CASES.md) use different histories, actions, scores, and decision times. Their switch counts must not be pooled with A or B.

This A/B audit is an evidence-boundary check. It does not establish closed-loop benefit, safe policy selection, generalisation to new layouts, or a physical explanation for the remaining misses. The true Actor update count is zero. No optimizer update or new policy rollout belongs to this material. The remote copy has not been verified.

## Reproduction

Run the stored-record checker with Python 3.9 or later.

    python3 -I -B t1090_ab_sets.py Stage_RAS_Review_T1090_v4.zip

The checker verifies the review ZIP digest, the S1 digest, the registered study cards, the 576 stored arm rows per study, the 192 one-factor pairs, the excluded diagonals, the frozen prediction arrays, and the saved summary. It also applies four in-memory corruption tests. The expected state is `EDITORIAL_AB_STORED_RECORDS_VERIFIED`.

The audit was completed without new inference, simulation, optimization, training, camera input, full-scene evaluation, external validation, promotion, or submission.

