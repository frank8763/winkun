# T738 Actor Adam transition control

State COMPLETE; complete True; reset final safe 7/12.

| checkpoint | safe/12 | collision | timeout |
|---|---:|---:|---:|
| original BC (T736 audited) | 8 | 0 | 4 |
| retain BC Adam, original4step (T736 audited) | 0 | 0 | 12 |
| reset Actor Adam, new4step | 7 | 2 | 3 |

Original control behavior is audited; T735 independent training reconstruction remains missing. New branch has its own live/shadow/independent update accounting. Shareddata/single seed and exposed12starts do not establish generalization or resolve old403 forgetting. Reset changes moment/preconditioner/bias-correction clock together; it is one optimizer-state intervention, not an invented algorithm. All originals and T698 retained, no automatic next experiment.
