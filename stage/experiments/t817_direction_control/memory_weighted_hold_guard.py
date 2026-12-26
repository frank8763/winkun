"""Pause Stage at a detected resource conflict within a physical hold."""

import time

import supervise_model_validation as supervisor


def make_guard(cutoff, *, audit=False):
    """Return a periodically sampled guard with a fixed absolute wall cutoff."""
    next_sample = float("-inf")

    def guard(physical=False):
        nonlocal next_sample
        if physical and audit:
            raise RuntimeError("Audit cannot advance physical simulation")
        if time.time() >= cutoff:
            raise TimeoutError("Stage role reached its fixed wall cutoff")
        if time.monotonic() < next_sample:
            return
        if any(supervisor.overlapping_pids().values()):
            supervisor.wait_for_clear_cores(cutoff)
            if time.time() >= cutoff:
                raise TimeoutError("Stage isolation reacquired after its fixed wall cutoff")
        next_sample = time.monotonic() + .25

    return guard
