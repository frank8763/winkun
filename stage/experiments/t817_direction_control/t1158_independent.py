"""Independent, source-only audit for T1158.

This file intentionally does not import the T1158 registration or main audit
helpers.  It reads only source text and the published JSON/NPZ artifacts.
"""
import ast
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'stage/runs/t817_direction_control/t1158_source_bounds'
NAMES = [
    't1097_returns', 't1100_timing', 't1102_coordination', 't1107_transfer',
    't1109_fork', 't1110_natural', 't1111_early', 't1124_two',
    't1130_turn', 't1137_hold',
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    with path.open() as f:
        return json.load(f)


def source_shape(path):
    source = path.read_text()
    tree = ast.parse(source)
    arange = []
    step_terms = []
    velocity_refs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == 'arange' and node.args:
                arange.append(ast.unparse(node))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            text = ast.unparse(node)
            if '.002' in text or '0.002' in text:
                step_terms.append(text)
        if isinstance(node, ast.keyword) and node.arg == 'velocity':
            velocity_refs.append(ast.unparse(node.value))
        if isinstance(node, ast.Subscript) and ast.unparse(node).endswith("['velocity']"):
            velocity_refs.append(ast.unparse(node))
    assert arange and step_terms and velocity_refs
    assert 'geom_xpos' in source and 'step_checked' in source
    assert "np.array(c['velocity'])" in source
    return dict(
        arange=arange,
        step_terms=step_terms[:6],
        velocity_refs=velocity_refs[:6],
        sha256=sha(path),
        has_stepwise_position=True,
        has_fixed_velocity_field=True,
    )


def main():
    reg_path = OUT / 'REGISTRATION.json'
    result_path = OUT / 'RESULT.json'
    summary_path = OUT / 'SUMMARY.npz'
    registration = read_json(reg_path)
    result = read_json(result_path)
    assert result['status'] == 'PASS_SOURCE_ONLY'
    assert result['physics'] == result['policy_queries'] == result['real_rows'] == 0
    assert result['solves'] == result['actor_updates'] == result['optimizer_steps'] == 0
    assert result['actor_gate'] == 'NO-GO' and result['training_authorized'] is False
    assert result['risk_head_fit'] is False and result['q_hat_fit'] is False
    assert result['closed_loop_benefit'] == 'NOT_MEASURED'

    rows = {}
    for name in NAMES:
        path = ROOT / f'stage/experiments/t817_direction_control/{name}.py'
        row = source_shape(path)
        rows[name] = row
        registered = registration['pins'][str(path.relative_to(ROOT))]
        assert registered == row['sha256']

    # Recompute the frozen intervals independently from the protocol constants.
    A_r = [0.946 - 0.525, 1.014 - 0.525]
    B_r = [1.17 - 0.27, 1.25 - 0.27]
    A_slow = [0.164, 0.220]
    A_fast = [A_r[0] / 1.53, A_r[1] / 1.33]
    A_fast_edge = [A_r[0] / 1.807, A_r[1] / 1.792]
    B_fast = [B_r[0] / 1.71, B_r[1] / 1.52]
    B_slow = [B_r[0] / 1.95, B_r[1] / 1.76]
    overlap = [max(B_fast[0], B_slow[0]), min(B_fast[1], B_slow[1])]
    summary = result['summary']
    for key, expected in {
        'A_r_D': A_r, 'B_r_D': B_r, 'A_slow': A_slow,
        'A_fast': A_fast, 'A_fast_edge': A_fast_edge,
        'B_fast': B_fast, 'B_slow': B_slow, 'speed_overlap': overlap,
    }.items():
        assert np.allclose(summary[key], expected, rtol=0, atol=1e-12), key
    with np.load(summary_path, allow_pickle=False) as data:
        assert set(data.files) == {'ranges', 'speed_overlap'}
        assert data['ranges'].shape == (1, 10)
        assert data['speed_overlap'].shape == (2,)
        assert np.allclose(data['speed_overlap'], overlap, rtol=0, atol=1e-12)

    independent = dict(
        status='PASS_INDEPENDENT_SOURCE_ONLY',
        entries=len(rows),
        source_rows=rows,
        recomputed=dict(A_r_D=A_r, B_r_D=B_r, A_slow=A_slow,
                        A_fast=A_fast, A_fast_edge=A_fast_edge,
                        B_fast=B_fast, B_slow=B_slow,
                        speed_overlap=overlap),
        main_result_sha256=sha(result_path),
        summary_sha256=sha(summary_path),
        registration_sha256=sha(reg_path),
        actor_gate='NO-GO',
        physics=0,
        policy_queries=0,
        real_rows=0,
        optimizer_steps=0,
        actor_updates=0,
        risk_head_fit=False,
        q_hat_fit=False,
        closed_loop_benefit='NOT_MEASURED',
        remote='NOT_VERIFIED',
        pid=os.getpid(),
        cpu=sorted(os.sched_getaffinity(0)),
        wall_ns=time.time_ns(),
    )
    output = OUT / 'INDEPENDENT.json'
    with output.open('x') as handle:
        json.dump(independent, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')
    assert read_json(output) == independent
    print(json.dumps(independent, sort_keys=True))


if __name__ == '__main__':
    main()
