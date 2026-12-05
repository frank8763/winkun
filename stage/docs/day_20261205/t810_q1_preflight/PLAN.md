# T810 Q1 four-arm zero-physics preflight

This is a qualification step for the prospective Q1 validation protocol. It checks the four arm definitions on seeds 0 and 1 before any native rollout.

The arms are `G` unprojected conflict replay, `M_cmd` local executable-command acceptance, `M_state` local command plus recurrent-state acceptance, and `C_state` consequence-conditioned weights plus the recurrent-state acceptance gate. The two retained records are used only for the acceptance gate. Recent and held-out contracts are not used to construct updates.

The preflight requires distinct final policy hashes, nonzero updates for every arm and batch, at least four active state-gated batches, a nonzero consequence-conflict interaction for `C_state`, rejection of a synthetic unsafe update, and exact rollback. It performs zero native physics steps.

