"""Polish a dual iterate on its active constraints without changing the bounds."""

import numpy as np


MAX_POLISH_STEPS = 32


def polish(gram, bounds, multipliers, tolerance):
    active = set(np.flatnonzero(multipliers > 0))
    best = multipliers.copy()

    def violation(x):
        return max(0., float((bounds - gram @ x).max()))

    best_violation = violation(best)
    for attempt in range(1, MAX_POLISH_STEPS + 1):
        indices = sorted(active)
        if not indices:
            break
        system = gram[np.ix_(indices, indices)]
        solution = np.linalg.lstsq(system, bounds[indices], rcond=1e-13)[0]
        if solution.min() < 0:
            active.remove(indices[int(np.argmin(solution))])
            continue
        candidate = np.zeros_like(multipliers)
        candidate[indices] = solution
        gap = violation(candidate)
        if gap < best_violation:
            best, best_violation = candidate, gap
        if gap <= tolerance:
            return best, attempt
        violated = int(np.argmax(bounds - gram @ candidate))
        if violated in active:
            break
        active.add(violated)
    return best, attempt
