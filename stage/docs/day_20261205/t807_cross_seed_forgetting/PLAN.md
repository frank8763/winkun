# T807 cross-seed forgetting pressure

Two T786 seeds, four arms, and ten fixed update batches. U is uniform replay, G is gradient-conflict replay, M_cmd is the T804 local command gate, and M_state is the T806 command plus recurrent-state gate. Each arm is evaluated on two old tasks, one seed-specific new task, and one held-out task. A usable forgetting signal requires U or G to lose a parent-safe old task on both seeds. M_state must reduce old-task losses without sacrificing new or held-out tasks.
