# T813 consequence-label qualification result

T813 passed with zero native physics steps. It read 32 completed T811 terminal records and found two outcome classes in this panel. Successful records received label 0. Collision records received labels 3.4489306034, 3.4535511952, or 4.0 from the frozen remaining-distance term. The success and failure label ranges are disjoint.

For two seed-specific candidate updates, the weighted consequence score based on actual executable-command change was nonconstant. Seed 0 scores ranged from 0.0001768 to 0.0019807, with the two collision records receiving the two largest scores. Seed 1 scores ranged from 0.0001884 to 0.0008837, with the collision record receiving the largest score. This is a data-contract qualification, not a native safety result or a trained consequence critic.

No held-out record was used to construct an update. No native physics or optimizer run was started by T813, and the forbidden tasks were not accessed. The next mechanism check may use this frozen label only in a same-candidate acceptance ablation. It must not be tuned after native outcomes are observed.
