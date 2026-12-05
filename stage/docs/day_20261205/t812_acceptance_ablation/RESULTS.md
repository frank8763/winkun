# T812 matched-candidate acceptance ablation

T812 performed zero-physics replay on two seeds, six batches, and four acceptance arms. Every arm received the same unprojected `G` post-Adam candidate at each batch. Only the acceptance rule differed.

The preflight failed the consequence-arm qualification. `U`, `M_cmd`, and `M_state` produced distinct policies and nonzero accepted updates. The `C_accept` arm produced exactly the same final policy hash as `M_state` on seed 0 and seed 1. Its consequence rollback never triggered in any of the 12 batches. The measured normalized consequence changes were below the fixed 0.25 rollback margin on both seeds.

This means the current consequence proxy is too weak to define an independent acceptance mechanism. It does not justify a native run and does not justify changing the margin after inspecting the outcome. The result is a mechanism-definition failure, not evidence that consequence-aware acceptance is ineffective in general.

No native physics, forbidden-task access, or held-out update construction occurred.

