# Reading the evidence for action ranking and minimum clearance

Companion to the anonymous review package, version 5 · 18 December 2026

The quickest check uses archived predictions. It recovers the denominators, the change in the only qualifying action, and the development errors without replaying a vehicle. The two figures refer to **Study B**. Identifiers such as L81 start again in other panels.

## Verify the archive and check five results

Start in the directory containing `Stage_RAS_Review_T1090_v5.zip`. The following commands use a POSIX shell, `sha256sum` and Python 3.10 or later. The S11 check uses only the Python standard library. Keep the original ZIP intact. Run in a fresh directory so that an earlier extraction cannot affect the results.

```sh
(
  set -eu
  archive="$PWD/Stage_RAS_Review_T1090_v5.zip"
  digest=fed7587893e413b4b1ec4a271b94dd8c070fd9c706841b6ec962e53ec0cedf10
  printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -
  mkdir verify-v5
  cd verify-v5
  python3 -I -B -m zipfile -e "$archive" .
  sha256sum -c SHA256SUMS
  for i in 1 2 3 4 5 6 7 8 9 10 11
  do
    python3 -I -B -m zipfile -e "Review/Supplement_S$i.zip" "S$i"
  done
  python3 -I -B S11/verify.py "$archive"
)
```

The last line of a successful check reads **PASS. Five stored-record checks matched.** Read `S11/ab.json` for the distinct starts and layouts in Table 2, `cf.json` for Table 4, `folds.json` for the two development RMSEs, `bound.json` for the changes in Table 9 and `expected.txt` for cross-package checks. Each of these files is inside `verify-v5/S11/`.

Keep the eleven directories separate. S1 adds a subdirectory. S2–S11 place their files directly in the destination, and six packages contain different scripts named `reproduce.py`. A shared extraction directory can silently replace data, code and checksum lists.

## How Figures 1 and 2 relate to the tables

In `S1/Supplement_S1/study_B.json`, `starts` holds one record per start. Figure 1 plots `delta` against `pred.direct` and `pred.split`. The two columns in the table below are compared on the same records. A positive difference favors the larger drive. The figure includes small measured differences, and nearby marks overlap.

| Study B calculation | Direct regression | Per-person regression |
|---|---:|---:|
| RMSE over all 192 starts | 0.06521 | 0.03494 |
| Opposite signs among all 192 plotted starts | 43 | 8 |
| Opposite signs among the 9 starts excluded from direction scoring | 5 | 5 |
| Direction errors among 183 eligible starts | 38 | 3 |
| Correct directions in Table 1 | 145/183 | 180/183 |

Eligibility requires `prefix ≥ 0.05 m` and `|delta| ≥ 0.01`. All 192 prefixes met the clearance condition. Only the magnitude condition excluded starts. Neither predictor tied. The per-person model corrected 36 eligible errors and introduced one at L81. Its other two eligible errors were L24 and L162. The two losses on unchanged pairs in Table 2 share that single new error, at L81–L83 for front position and L80–L81 for rear position.

Figure 2 compares smaller and larger drive, in that order. For arm `j` equal to 0 or 1, multiply `min(gaps[j])` and `min(pred_gaps[2*j:2*j+2])` by 1,000 to obtain measured and predicted millimetres. The `arms` array has a different order. It begins with nominal control, followed by smaller and larger drive. Qualification requires arrival and at least 50 mm throughout the run for all three pedestrians. A correct ranking need not identify the entire qualifying set.

| Study B start | Nominal minimum (mm) | Measured smaller / larger (mm) | Estimated smaller / larger (mm) | Change from direct to per-person regression |
|---|---:|---:|---:|---|
| L125 | 47.78 | 52.61 / 46.47 | 50.67 / 43.71 | Corrected the direction when smaller drive alone qualified |
| L81 | 54.14 | 56.19 / 47.98 | 59.25 / 61.24 | Introduced a direction error when nominal control also qualified |

Among the ten starts where only smaller drive qualified out of the two interventions, nominal control also qualified at four. Both methods scored 3/4 in this subgroup. They disagreed twice. The per-person model corrected L130 and lost L81. In the other six starts it corrected L125, raising the score from 5/6 to 6/6. The illustration shows two selected cases. It does not estimate their prevalence.

Use the stored precision for differences. For example, L81's measured advantage rounds to 8.20 mm even though subtracting the two printed values gives 8.21 mm. The overestimates were 3.07 mm for smaller drive and 13.26 mm for larger drive. Their difference of 10.19 mm reversed the order.

## Other checks by research question

Run each command from the indicated directory under `verify-v5/`. Use the default Python assertion settings. Do not set `PYTHONOPTIMIZE` or use `-O`. Several scripts import adjacent modules, so keep the standard import path for S1–S10. S1 and S3–S9 use NumPy. The plotting command also requires Pillow and Liberation Sans Regular and Bold. S2 and S10 use only the standard library.

| Directory | Command | Evidence |
|---|---|---|
| `S1/Supplement_S1` | `python3 -B reproduce.py` and `python3 -B check_tables.py` | Tables 1–3, directions, branch outcomes and coefficient checks. Compare with `expected.txt` and `expected_checks.txt`. |
| `S1/Supplement_S1` | `FIGURE_DIR=../../plots python3 -B plot_figures.py` | Figures 1–2 from Study B. The font paths are listed in the script. Font or renderer changes may alter the PNG bytes. |
| `S2` | `python3 -B verify_stress.py` | Sections 6.6–6.7, the first sustained-intervention panel and the two-family follow-up |
| `S3` | `python3 -B check_extended.py` | Section 6.5 and Sections 6.8–6.10, including C–F, the front-position comparison and missing rays |
| `S4` | `python3 -B reproduce.py` | Component margins and the crossed layouts |
| `S5` | `python3 -B reproduce.py` | Action-conditioned pose and clearance |
| `S6` | `python3 -B reproduce.py` | Longitudinal response to rear speed |
| `S7` | `python3 -B reproduce.py` | Displacement level and change with speed |
| `S8` | `python3 -B reproduce.py` | Segmented predictions and mechanical diagnostics |
| `S9` | `python3 -B reproduce.py` | Wheel tracking and longitudinal motion. The script prints JSON. |
| `S10` | `python3 -B check_tables.py` and optionally `python3 -B recount.py` | Tables 8–9, the 27 development comparisons and later observation times |

Overlapping records in S4–S10 do not provide independent replications. Later observations cannot inform the 3.6 s decision. A switch rate is undefined when there are no observed switches. The package omits full trajectories, controller weights and simulator assets. The checks establish consistency of derived records. No policy was updated or evaluated using these predictors to control the vehicle.
