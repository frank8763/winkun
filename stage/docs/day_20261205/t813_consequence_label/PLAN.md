# T813 consequence-label qualification

T812 showed that action MSE did not create an independent consequence gate. T813 uses completed native terminal records to define an ordinal outcome label. Success is 0, timeout is `1 + min(2, remaining_m)`, collision is `2 + min(2, remaining_m)`, and administrative incompletion is `3 + min(2, remaining_m)`.

The label is only a frozen outcome descriptor. It is not treated as an online critic or a new native result. A candidate update is scored by its actual executable-command change on the record, multiplied by the frozen consequence weight. The zero-physics gate requires success and failure labels to separate and the candidate-weighted score to be nonconstant. Held-out records are evaluated only and are not used to construct updates. No native continuation is admitted by this preflight.

