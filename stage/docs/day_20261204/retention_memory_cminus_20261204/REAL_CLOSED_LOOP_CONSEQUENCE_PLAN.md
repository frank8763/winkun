# Minimal native consequence replacement plan

The C* and C-minus result isolates the regression to the offline dynamic
consequence and interaction terms. The next test replaces that signal with
two native rollouts from the same parent policy.

## Arms

G keeps conflict-only replay and uses no consequence signal.

C_offline is the current C* rule. It uses the archived action-error and
archived terminal-distance proxy. It is retained as the negative mechanism
control.

C_live uses the same conflict term and the same PPO/Adam update count, but its
replay consequence comes only from the two native probe rollouts. The probes
are run from the locked seed-1 initial contracts for `dev_task6_04` and
`dev_task7_14` before any arm update. Their labels are fixed by the terminal
contract. Collision receives risk 1, timeout risk 0.75, and safe goal risk 0.
No archived terminal distance or archived action error enters C_live.

The two probe records are shared input data. G and C_offline do not use their
labels, while C_live uses only the recorded terminal flags. The update count,
Adam initialization, training bytes, and parent checkpoint are identical.

## Native evaluation

After the three updates, each arm runs the same three deterministic tasks.

- `dev_task6_21` is the retained old task.
- `t502_field_sector5_offset1` is the recent pressure task where C* timed out.
- `dev_task4_22` is the held-out task.

The two probe episodes plus nine evaluation episodes give eleven complete
records. The probe episodes are labeled `consequence_probe` and are excluded
from the old/new success table.

## Gates

The zero-physics gate passes only when the C_live implementation contains no
offline consequence or terminal-distance input, the C_live policy hash differs
from G, all three policies produce executable command changes, and the
held-out task is absent from the update inputs.

The native retention gate requires all three arms to safely reach the old and
held-out tasks. The pressure gate requires C_live to safely reach
`t502_field_sector5_offset1` and to be no worse than G. A stronger mechanism
result is C_offline timeout, G safe, and C_live safe. If G and C_live both
fail, the native consequence replacement is not useful. If all three succeed,
the replacement is feasible but has no measured advantage.

## Budget

| resource | cap |
|---|---:|
| native records | 11 |
| physics steps | 360,000 |
| commands | 14 |
| main science | 600 s |
| independent audit | 90 s |
| backup readback | 180 s |
| new output | 10 MiB |
| admission margin | 14 MiB |

The plan is recorded for confirmation. No native experiment is launched by
this document.
