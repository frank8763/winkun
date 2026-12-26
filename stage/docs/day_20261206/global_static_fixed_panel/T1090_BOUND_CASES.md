# Why correct action rankings missed two of three switches

Reading note for Section 6.12 and Table 9. This is a post hoc breakdown of two previously examined panels at 3.6 s. The observations, models, margins and decision rules are unchanged.

**In H1, the predictor ranked both actions correctly at both ends of every true switch. It recovered the qualifying sets in only one of the three pairs. Both failures were already present before the final allowance.** In H2, no pair switched between opposite sole qualifying actions. A switch detection rate for H2 is undefined.

![All three measured switches in H1. U clears the threshold only at the fast endpoint. Bound crosses it once, stays below it once and stays above it once.](T1090_BOUND_CASES.png)

[Vector figure](T1090_BOUND_CASES.svg) · [Panel records and expected counts in S10](submission_T1090/Supplement_S10.zip) · [Arithmetic check](../../../experiments/t817_direction_control/t1090_bound_cases.py) · [Numerical output](../../../runs/t817_direction_control/t1090_bound_cases/cases.json)

## Three switches, two distinct errors

A and U share the initial increase in drive. At 3.6 s, U resumes the frozen controller and A reduces drive until 6 s. All U and A branches in H1 and H2 reached the goal. Qualification also required at least 50 mm of clearance throughout. For these three pairs, A alone qualified at the slow endpoint and U alone at the fast endpoint. The A decisions were unchanged and correct. Thus the decisive question was whether the U estimate crossed 50 mm in the correct direction.

| H1 slow → fast | Measured U change (mm) | Adjusted U change (mm) | Mean signed error across the two starts (mm) | Predicted sets, slow → fast |
|---|---:|---:|---:|---|
| L01 → L03 | +1.398 | +0.792 | +0.598 | A → U |
| L09 → L11 | +1.961 | +1.133 | −1.799 | A → neither |
| L36 → L38 | +3.175 | +0.065 | +0.637 | A and U → U |

The change is the fast endpoint minus the slow endpoint for U. Mean signed error is the average adjusted U estimate minus the average observed U clearance. The ranking in Table 9 compares A against U at a single endpoint. A correct sign for that comparison does not locate either action relative to 50 mm.

**L11 was already underestimated.** The recorded U minimum was 50.4668 mm. The point estimate was 48.4376 mm, falling to 48.2539 mm after the allowance. The error before that subtraction was −2.0293 mm using unrounded values. The final subtraction deepened an existing miss.

**L36 and L38 were almost indistinguishable to the predictor.** The estimated U change captured only 2.0% of the measured change. Both adjusted estimates exceeded 50 mm. A common shift can move their average but leaves the 0.065 mm separation unchanged. For example, centring these estimates at the measured pair average of 49.7644 mm gives 49.7319 and 49.7969 mm. Both would fall below the criterion. This identity uses observed outcomes for interpretation only.

## What changed after the allowance

S10 stores the point estimates in `rank` and the adjusted values in `scores.Bound`, both in U, A order. The point values already include the median correction for body tilt. The remaining front allowance was 0.18365 mm, the difference between the full empirical correction of 0.20884 mm and the median correction of 0.02518 mm, calculated before rounding. The future front component limited the predicted U minimum at all six switch endpoints and all six starts whose U decision changed. Component identities were checked in the archived component records. S10 alone provides the joint scores.

| Panel | U retained before → after | False U permissions before → after | False permissions removed | Newly missed U | Missed U at both stages |
|---|---|---|---|---|---|
| H1 | 27/30 → 24/30 | 3/34 → 2/34 | L32 | L48, L50, L62 | L11, L42, L60 |
| H2 | 26/31 → 25/31 | 3/33 → 2/33 | L54 | L32 | L31, L36, L44, L48, L50 |

Each panel restarts its case numbering. H1 L32 measured 49.9871 mm, so the rejection corrected an error. H2 L32 measured 50.3447 mm, so its rejection lost a qualifying action. The four remaining false permissions were H1 L23 and L36 and H2 L27 and L46. They indicate clearance violations on recorded arrivals. No predictor issued a command.

One fewer spurious switch also needs interpretation. In H1 the predicted switch at L60 → L62 disappeared because the allowance rejected the qualifying U at L62. U was already missed at L60. The number of spurious switches fell from two to one while the number of correct U decisions in that pair fell from one to zero. In H2 the three spurious switches persisted. All counts describe the saved decisions on these panels.

## How to check the arithmetic

Use Python 3.9 or later with the standard library. Pass either the review ZIP or its S10 member to the checking script.

    python3 -I -B t1090_bound_cases.py Stage_RAS_Review_T1090_v4.zip

The script verifies the S10 input digests. It compares point scores at or above 0.05 m with adjusted scores strictly above 0.05 + 10⁻¹² m. This tolerance changes no U point decision on these panels. Its clearance triples are measured, point and adjusted values in mm. Each switch key is the slow start index, with the fast partner two indices higher. The switch arrays and counts are checked against saved S10 data. The reader can check the six threshold crossings without the simulator, controller or training code.

This breakdown uses four layout families per panel, with repeated speeds, reflections and controllers. It adds no new test layouts and does not identify a physical cause of prediction error. The original H2 audit was interrupted and the outcomes were checked separately. No observations later than 3.6 s enter the estimates. No closed-loop benefit was tested.
