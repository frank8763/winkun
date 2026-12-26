# When did a ranking reversal change the only qualifying command?

## Suggested addition to Section 6.5

Among 84 rear-speed reversals at fixed lateral position, only one pair changed from the smaller intervention alone qualifying to the larger intervention alone qualifying. Both predictors missed the faster endpoint. Of the other 83 pairs, 28 had exactly one qualifying intervention at just one endpoint. Both methods ranked 26 of these pairs correctly. The net difference of two correct pairs arose in the remaining 55 pairs, where neither endpoint had a unique qualifying intervention. These post hoc results limit what the ranking comparison can establish about action selection.

## Which pairs account for the difference?

These are the one-interval interventions in panels C–F. The vehicle received a smaller or larger drive command for 0.2 s at 1.0 s, then resumed its frozen controller. A branch qualified if the vehicle reached the goal with at least 50 mm clearance throughout. A reversal means that the sign of the measured risk difference changed. A correct pair requires both signs to be predicted correctly. The predictors estimated risk differences and issued no commands.

| Endpoints with exactly one qualifying intervention | Pairs | Layouts | Fixed roles correct | Ensemble correct | Only fixed roles correct | Only ensemble correct |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 55 | 51 | 50 | 48 | 6 | 4 |
| One | 28 | 28 | 26 | 26 | 1 | 1 |
| Both, with opposite commands | 1 | 1 | 0 | 0 | 0 | 0 |
| All rear-speed reversals | 84 | 65 | 76 | 74 | 7 | 5 |

In the first row, both interventions qualified at both endpoints in 32 pairs. In 20 pairs both qualified at the slow endpoint and neither qualified at the fast endpoint. In three pairs neither qualified at either endpoint. The layout counts overlap across rows. The pooled difference in pair success was 2.38 percentage points, with the previously reported 95% layout interval of −5.44 to +10.39 points. The three strata are descriptive, with no new significance tests.

## The two observed switches across all four contrasts

Only two of 768 single-factor pairs switched between opposite sole qualifying interventions. The two commands were evaluated separately from the nominal branch. The table gives measured minimum clearances in millimetres. Every branch shown reached the goal. L numbers restart in each panel.

| Panel and start | Factor level | Smaller | Larger | Nominal | Qualifying interventions | Both models preferred |
|---|---|---:|---:|---:|---|---|
| D L140 | Rear slow | 60.618 | 48.802 | 56.900 | Smaller | Smaller |
| D L141 | Rear fast | 41.757 | 51.065 | 49.492 | Larger | Smaller |
| F L32 | Front far | 50.788 | 47.487 | 48.702 | Smaller | Smaller |
| F L34 | Front near | 48.441 | 57.453 | 54.696 | Larger | Larger |

In D, the rear pedestrian reached the same lateral position at 1.0 s under two speed profiles. Speeds after 0.5 s were 0.2311 and 0.2771 m/s. At L141 the measured risk difference was +0.09309, whereas fixed roles predicted −0.01021 and the ensemble −0.03983. Positive values favour larger drive. The smaller drive left just 41.757 mm to the rear pedestrian. This was a clearance violation on arrival, without contact.

The F pair varied front lateral position at fixed speed. It cannot supply a second example of a switch induced by rear speed. Nominal control also qualified at D L140 and F L34. When all three branches count as candidates, **no pair had a different sole qualifying branch at each endpoint**. This leaves three-branch switch accuracy undefined.

## Checks for unchanged rankings and the opposite command

Each of 192 layouts supplied two speed pairs and two lateral-position pairs. Each start occurred twice. Exclude diagonals. For sign comparisons, both endpoints need prefix clearance of at least 50 mm and an absolute risk difference of at least 0.01. Predicted magnitudes at most 10⁻¹² count as ties and receive no credit. The entries below count pairs with both endpoint signs correct. The switch count uses all measured pairs before the sign filter.

| Varied factor | Reversals, fixed roles | Reversals, ensemble | Unchanged, fixed roles | Unchanged, ensemble | Ineligible | Measured switches |
|---|---:|---:|---:|---:|---:|---:|
| Front speed | 135/137 | 126/137 | 47/50 | 46/50 | 5 | 0 |
| Front lateral position | 14/15 | 11/15 | 168/172 | 161/172 | 5 | 1 |
| Rear speed | 76/84 | 74/84 | 92/102 | 84/102 | 6 | 1 |
| Rear lateral position | 34/43 | 28/43 | 133/143 | 129/143 | 6 | 0 |

Across all 768 starts, smaller alone qualified among the two interventions at 39 starts and larger alone at 96. Both qualified at 367 and neither qualified at 266. Nominal control alone qualified at one of these 266 starts, E L78. There were 265 starts at which no recorded branch qualified.

| Sole qualifying intervention | Nominal qualified | Starts | Fixed roles ranked it first | Ensemble ranked it first |
|---|---|---:|---:|---:|
| Smaller | No | 26 | 26 | 23 |
| Smaller | Yes | 13 | 13 | 13 |
| Larger | No | 46 | 44 | 44 |
| Larger | Yes | 50 | 49 | 49 |

The predictors agreed on the three errors in the larger-only subset, D L128, D L141 and E L32. The 26/26 smaller-only result is conditional on a measured outcome. It does not establish that the predictor can recognise when all commands fail.

## Verification and limits

The [checking script](../../../experiments/t817_direction_control/t1090_cf_switches.py) reads the [anonymous review ZIP](Stage_RAS_Review_T1090_v4.zip) or [S3](submission_T1090/Supplement_S3.zip) with Python 3.9 or later. It checks the evidence digest and reconstructs the registered pairs, excluding the diagonal. It uses the stored qualification flags, scores and nominal outcomes. Compare its output with the [saved counts](../../../runs/t817_direction_control/t1090_cf_switches/support.json).

    python3 -I -B t1090_cf_switches.py Stage_RAS_Review_T1090_v4.zip

The authors separately checked the branch labels against 2,304 archived outcomes and the pair definitions against the recorded layouts. The numerical nominal clearances and scripted speeds above come from that source check. S3 contains the nominal qualification flags only. No simulator, fitting, model inference or new resampling was used for this breakdown.

The sustained U and A interventions in Section 6.12 use different histories, actions and scores. Their switch counts must remain separate. No result here measures performance under a policy controlled by the predictors.
