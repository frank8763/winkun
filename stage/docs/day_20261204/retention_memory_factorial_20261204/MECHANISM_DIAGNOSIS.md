# U/G/O/C mechanism diagnosis

The first zero physics preflight failed its arm separation gate. Its gradient
score was `max(0, -cosine(g_memory, g_current))`. Seed 0 had aligned memory and
current gradients, so both scores became zero. G then used the same weights as
U. C used the same weights as O. The resulting policy hashes confirmed the
collapse.

The corrected score is the continuous conflict pressure

`conflict = 0.5 * (1 - cosine(g_memory, g_current))`.

It preserves the ordering from aligned to opposed gradients and keeps a
measurable signal when gradients are aligned. U uses uniform weights. G uses
the conflict pressure. O uses closed loop consequence weights. C combines both.

The corrected preflight has zero native physics, eight optimizer updates per
arm and seed, distinct policy hashes for all four arms at both seeds, distinct
parameter update norms for all four arms at both seeds, and a passing
post-Adam command gate.
