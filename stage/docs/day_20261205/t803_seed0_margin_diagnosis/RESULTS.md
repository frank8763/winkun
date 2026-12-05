# T803 seed-0 command-margin diagnosis

The six-batch zero-physics replay passed. U, G and D were reconstructed from the same checkpoint. With the seed-0 native risk vector equal to zero, D had the exact same policy hash and command trace as G.

On both retained old-task records, command drift from the initial checkpoint grew from the first batch onward. The G-versus-U executable sequence first became materially separated around decision 25 and steering divergence became large around decision 27. This divergence occurs after recurrent state propagation, so a small post-Adam difference can become a later trajectory difference.

The result explains why T802 D could not repair seed 0. Risk gating is inactive when the native probe reports zero risk. A new candidate must use a retained-task command-margin gate that can act even when the native risk label is zero.

No native simulator was started. `dev_task6_00`, its derivatives, and `dev_task6_23` were not accessed.
