"""Regression for the actual T792 preflight gate, without models or physics."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import budget_clock as B


def test():
    root = Path(__file__).resolve().parents[3]
    tree = ast.parse(Path(__file__).with_name('run.py').read_text())
    gate = next(n for n in ast.walk(tree) if isinstance(n, ast.Assert)
                and isinstance(n.msg, ast.Constant)
                and n.msg.value == 'Preflight exceeded its 30-second slice')
    expr = compile(ast.Expression(gate.test), 'actual_t792_preflight_gate', 'eval')
    cost = json.loads((root / 'stage/docs/day_20261201/t792/COST_RECONCILIATION.json').read_text())
    before = dict(started=0., paused_total=0., paused_at=None, limit=120.)
    stopped = B.pause(before, 1.)
    after = B.resume(stopped, 1. + cost['main_paused_s'])
    original_wall = cost['main_full_unit_s']
    assert not eval(expr, dict(time=SimpleNamespace(time=lambda: original_wall), end=150, preflight_end=None))
    work = B.elapsed(after, original_wall)
    assert abs(work - cost['main_outside_pause_s']) < 1e-10
    assert eval(expr, dict(time=SimpleNamespace(time=lambda: work), end=150, preflight_end=None))
    assert B.elapsed(dict(started=None, paused_total=0., paused_at=None), 900.) == 0
    assert B.elapsed(stopped, 1e6) == 1.
    # Actual work still exhausts the unchanged 30-second preflight allowance.
    for end, preflight_end in ((150, None), (95, 30.)):
        assert eval(expr, dict(time=SimpleNamespace(time=lambda: 29.99), end=end,
                               preflight_end=preflight_end))
        assert not eval(expr, dict(time=SimpleNamespace(time=lambda: 30.), end=end,
                                   preflight_end=preflight_end))
    assert B.elapsed(after, 120. + cost['main_paused_s']) == 120.
    print('PASS: historical pause no longer consumes preflight; real 30s work still fails; outer stop retained')


if __name__ == '__main__':
    test()
