"""Read-only evidence arithmetic; never imports an experiment or loads a model."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / 'stage/docs/day_20261201/t792'
SOURCES = {}


def read(path):
    data = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def literal(path, name):
    data = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    for node in ast.parse(data).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(name)


def analyze():
    preflight = read(DOC / 'CONSTRAINED_PPO_FIXED_PREFLIGHT.json')
    lock = read(DOC / 'CONSTRAINED_PPO_NEXT_LOCK.json')
    rescue = read(DOC / 'old_drive_window/isolated_resume/RESULTS.json')
    for name, expected in preflight['source_sha256'].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert actual == expected, name
        SOURCES[name] = actual
    assert preflight['independent_results_exact']
    task = literal(ROOT / 'stage/experiments/t792_paired_noise/contract.py', 'TASK')
    labels = literal(ROOT / 'stage/experiments/t792_paired_noise/outcome_margin.py', 'LABELS')
    parent = lock['common_checkpoint']['archived_deterministic_evaluation']
    old_ids, recent_ids = lock['evaluations'][:2], lock['evaluations'][2:]
    assert all(parent[name]['safe'] for name in old_ids + recent_ids)
    assert rescue['independent_audit'] and rescue['result']['replay']['exact']
    trace = []
    for row in preflight['main']['policies']['C']['trace']:
        correction = row['correction']
        assert row['command']['endpoint_reached']
        assert correction['drive_parameters_bitwise'] and correction['backbone_bitwise']
        assert correction['radius'] > 0
        trace.append(dict(step=row['step'],
            correction_to_adam_step_ratio=correction['delta_l2']/correction['radius'],
            ppo_change=row['corrected_ppo']-row['proposal_ppo'],
            numeric_ppo_guard=correction['ppo_round_guard'],
            command_target_distance=row['command']['target_distance'],
            directional_halfspace_pass=row['command']['endpoint_reached']))
    return dict(
        state='SAVED_EVIDENCE_ARITHMETIC_ONLY',
        model_loads=0, forward=0, optimizer=0, native=0,
        constraint_scope=dict(task=task, seed=labels['seed3'][0],
            decision_index=labels['seed3'][1],
            final_correction_parameters='steer_adapter only',
            test_loss_task=lock['archived_W']['old_losses'],
            cross_history_transfer_not_proven=True),
        parent_competence=dict(old_safe=sum(parent[n]['safe'] for n in old_ids),
            recently_learned_safe=sum(parent[n]['safe'] for n in recent_ids),
            tests_new_acquisition=False),
        prior_window_rescue=dict(task=rescue['result']['task'],
            archived_failure_physics=rescue['result']['archived_w_collision_physics'],
            intervened_channel='drive',
            intervention_physics=rescue['result']['branch']['intervention_physics'],
            safe_exact_repeat=True,
            applies_to='Original W archive only; not a demonstrated cause for fixed-batch W-prime'),
        constrained_steps=trace,
        limitations=[
            'A successful drive intervention does not establish that steering cannot rescue the task.',
            'Post-Adam correction ratios measure displacement, not retained learning or closed-loop competence.',
            'A passed action halfspace is not exact action imitation or a safe-outcome set.',
            'The existing C/F/S plan tests exposed-panel retention, not new capability acquisition.',
        ],
        input_sha256=SOURCES,
    )


if __name__ == '__main__':
    print(json.dumps(analyze(), ensure_ascii=False, indent=2, allow_nan=False))
