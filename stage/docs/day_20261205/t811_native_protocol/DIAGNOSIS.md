# T811 zero-physics alignment diagnosis

The descriptive comparison uses `G` as the same-panel reference. Every projected arm changes executable actions from the first saved decision, so the gates are not acting as a late correction after an identical prefix. The number and magnitude of changed action rows vary by arm and task. This is a trajectory-alignment observation, not a causal attribution because each arm has a different learned parameter sequence before native evaluation.

The native losses are therefore consistent with the current gates changing the action field too early or too broadly. The state gate loss on seed 0 `dev_task6_21` and the consequence-state losses on seed 1 `hold_task6_06` and seed 0 `t502_field_sector2_offset1` cannot be interpreted as proof that state or consequence information is intrinsically harmful. They show that the present acceptance design does not preserve the old/recent panel under the T811 stress protocol.

The correct next scientific comparison is a matched post-update acceptance ablation that freezes the same candidate update and changes only the acceptance rule. It must compare no acceptance, command-only acceptance, state acceptance, and consequence-weighted acceptance on identical candidate checkpoints. A new learner or another task sweep is not justified until that zero-physics ablation is specified and passes its non-freezing and rollback checks.

