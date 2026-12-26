# T1158 source-bounds read-only report

## Decision

The source-only subaudit passed, but the full T1158 protocol is incomplete and
must not be reported as passed. Registration, AST checks, interval bounds, and
the limited independent source audit passed. The required eight-grid error
thresholds, eight counterexample pairs, intermediate-point maximum check,
mixed-group separation, and independent 3x4 convex-hull recomputation are
absent from the artifacts. Actor, optimizer, risk-head, and Q-proxy work remain
`NO-GO`.

## Registration repair

The repaired checklist uses the actual T1157 predecessor manifest. The
predecessor receipt and SHA ledger contain 69 unique pins before the current
source pins are added, and the final registration contains 93 pins. The retired
PID/startticks set contains 192 unique pairs. The earlier 66-pin and 187-pair
assertions were retained as engineering failure evidence and were not used for
the successful registration.

Registration SHA-256 is
`1b6658032cf13897a7847af657e75cc93f19170ba9e29e2839f9b022988ec1e8`.

## Source-only result

All ten frozen entries passed AST checks for a step-indexed linear position
table, a fixed velocity field, and the `geom_xpos`/`step_checked` consistency
check. The audit did not call an entry point or read decisions, ticks,
trajectories, model weights, layouts, or holdout data.

The independently recomputed generator ranges are as follows.

| quantity | interval |
| --- | --- |
| T1097 distance `D` | 0.421–0.489 m |
| T1097 slow speed | 0.164–0.220 m/s |
| T1097 main fast branch | 0.275163399–0.367669173 m/s |
| T1097 edge fast branch | 0.232982844–0.272879464 m/s |
| T1109 distance `D` | 0.900–0.980 m |
| T1109 fast speed | 0.526315789–0.644736842 m/s |
| T1109 slow speed | 0.461538462–0.556818182 m/s |
| T1109 fast/slow overlap | 0.526315789–0.556818182 m/s |

For endpoint position error `epsilon`, the two-frame and six-frame velocity
error coefficients are `2/delta_t`, equal to 10 and 2 m/s per metre of epsilon.
They are coefficients, not measured errors. The source audit leaves
post-decision velocity unknown and therefore makes no claim about collision,
50 mm clearance, closed-loop return, or policy value.

## Protocol completeness audit

`PROTOCOL_AUDIT.json` records `INCOMPLETE_PROTOCOL_AUDIT`. The canonical NPZ
contains only `ranges` and `speed_overlap`. There are no fields for critical
epsilon values, the four time windows in each of the two groups, eight legal
counterexamples, intermediate extrema, mixed-group separation, convex-hull
vertices, or the required 1e-9 numerical agreement. Consequently no protocol
level pass or scientific bound is claimed here.

## Independent review and retained failures

The limited independent source audit is `INDEPENDENT.json` and has status
`PASS_INDEPENDENT_SOURCE_ONLY`. It rechecked the ten source hashes, the main
result, the NPZ fields, interval arithmetic, and the zero-physics state without
reusing T1158 helper functions. This is a subaudit and does not clear the
missing protocol checks above.

Three static false-negative receipts and their intermediate files are retained
under `t1158_source_bounds_failures/`. They record the overly narrow T1100 AST
assumption, an intermediate array-shape error, and a tuple/list JSON round-trip
error. The protocol audit also records one prior audit JSON as an intermediate
artifact. None involved a simulator, a trajectory, a model query, an optimizer,
or an Actor update. The retained-file count is a lower bound on shell attempts,
because unlogged failed process starts cannot be reconstructed from the
repository.

All artifacts are local-only. Remote verification is `NOT_VERIFIED`.
