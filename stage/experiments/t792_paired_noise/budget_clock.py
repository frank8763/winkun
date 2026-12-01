"""Monotonic work budget. Resource waiting is bounded by a separate hard stop."""
import json
import time


def elapsed(state, now):
    if state['started'] is None:
        return 0.
    end = state['paused_at'] if state['paused_at'] is not None else now
    return max(0., end - state['started'] - state['paused_total'])


def pause(state, now):
    assert state['paused_at'] is None
    return dict(state, paused_at=now)


def resume(state, now):
    assert state['paused_at'] is not None and now >= state['paused_at']
    return dict(state, paused_total=state['paused_total'] + now - state['paused_at'], paused_at=None)


class WorkClock:
    def __init__(self, path, hard_end):
        self.path, self.hard_end = path, hard_end

    def time(self):
        assert time.time() < self.hard_end, 'Fixed outer wall stop'
        state = json.loads(self.path.read_text())
        assert state['started'] is not None, 'Work clock not admitted'
        used = elapsed(state, time.monotonic())
        assert used < state['limit'], 'Fixed active-work stop'
        return used
