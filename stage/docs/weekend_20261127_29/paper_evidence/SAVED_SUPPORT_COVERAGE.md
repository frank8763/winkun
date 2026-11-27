# Fixed support coverage on actual saved T761 trajectories

This is array-only posthoc analysis. No model or simulator is imported. Distances use the original fixed geometry and normalizer; no radius is changed. Shared-trajectory predicate, support, signal and progress bookkeeping match all recorded gate telemetry. This is not the missing T762 closed-loop experiment.

| Arm / case | Safe | Contact | Predicate decisions | Support decisions | Eligible decisions | Min distance/radius |
|---|---:|---:|---:|---:|---:|---:|
|normal / T761_layout0_sector0|0|0|325|7|1|0.793338|
|normal / T761_layout1_sector2|0|1|0|0|0|10.020728|
|normal / T761_layout2_sector4|0|1|0|0|0|10.250104|
|normal / T761_layout3_sector6|0|1|0|0|0|10.102997|
|latched / T761_layout0_sector0|1|0|93|7|1|0.793338|
|latched / T761_layout1_sector2|0|1|0|0|0|10.020728|
|latched / T761_layout2_sector4|0|1|0|0|0|10.250104|
|latched / T761_layout3_sector6|0|1|0|0|0|10.102997|

A ratio below1indicates support only at that actual recorded feature. It does not certify recoverability. Inactive early-contact cases may have neither predicate nor support opportunity; expanding support alone does not create an earlier original predicate. Even jointly altering the gate would leave avoidance capability unproved. Posthoc mask eligibility on latched observations cannot predict the mask controller after its first differing action. All scene/start pairs remain consumed and one-family; this analysis adds no independent samples.

## Consequence for radius-only proposals

Under the unchanged original predicate, the three observed contact cases have predicate=false at every actual normal-policy decision. Any support-only enlargement still yields signal=false on that same sequence. Given identical reset, deterministic native transition and frozen normal action, induction leaves those finite trajectories unchanged: a radius-only change has no opportunity to alter them before their recorded contact. This is a statement about these three actual finite traces and the specific gate contract, not global impossibility or proof that changing the predicate would succeed.

The closest fixed-support distance/radius is10.0207,10.2501and10.1030in the three cases. A uniform radius multiplication large enough to geometrically include even their closest feature is above10. The nearest protected-source feature reaches a fixed center's boundary at approximately2.0408times its current radius for each of the three centers (from original T753 nearest squared distances and downward-rounded radii). Such an enlargement would therefore destroy the original all-protected-features-supportfalse certificate. A broken certificate is not itself proof of a task loss: the separate predicate, execution and native trajectory still matter. These arithmetic observations neither perform a new radius construction nor authorize a radius sweep. No radius is modified.
