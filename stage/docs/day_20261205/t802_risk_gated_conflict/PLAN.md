# T802 risk-gated conflict decomposition

T801 showed that positive native-risk replay can amplify an old-task loss. T802 tests the mechanism before any native launch.

- `U`: uniform replay.
- `G`: conflict-only replay.
- `R`: native risk-only replay.
- `D`: risk-gated conflict, `w_i = 1 + 2 c_i (1-r_i)`.

The seed-1 native risk vector `[0,0.75]` is frozen from the completed cross-task probe. Seed 0 uses `[0,0]`. Six repeated batches use identical PPO records, Adam state and update count. A zero-physics gate requires distinct updates where the signal differs, all arms to change source commands, and the gated arm to reduce the risky-source update norm relative to G. Protected old-task command deviation must stay below 0.25 on the archived old-task records.

No native run is allowed if the gate fails. `dev_task6_00`, its derivatives, and `dev_task6_23` are excluded.
