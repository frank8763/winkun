"""Lock the two perturbations, the parent evidence and four one-shot actions."""
import copy
import math
import time
from pathlib import Path

import t778_common as C


def matching_jobs(obj, target):
    if isinstance(obj, dict):
        pose, goal = obj.get('fullfield_start_pose'), obj.get('fullfield_goal_xy')
        if pose is not None and goal is not None and 'circle_shift_x_m' in obj:
            if (math.isclose(obj['circle_shift_x_m'],target['circle_shift_x_m'],abs_tol=1e-12)
                    and all(math.isclose(x,y,abs_tol=1e-12) for x,y in zip(pose,target['fullfield_start_pose'],strict=True))
                    and all(math.isclose(x,y,abs_tol=1e-12) for x,y in zip(goal,target['fullfield_goal_xy'],strict=True))):
                yield obj.get('id','unnamed')
        for value in obj.values():
            yield from matching_jobs(value,target)
    elif isinstance(obj,list):
        for value in obj:
            yield from matching_jobs(value,target)


def main():
    assert not C.OUT.exists()
    old = C.read(C.PREVIOUS/'AUTHORIZATION.json')
    final = C.read(C.PREVIOUS/'POST_FINALIZER_CHECK.json')
    previous_units = [row['Id'] for row in final['actual_units']]
    assert len(C.exited(previous_units)) == 150
    C.resources()
    units = {k:f'stage-t778-{k}.service' for k in C.CAPS}
    C.exited(list(units.values()))
    jobs = {key:copy.deepcopy(old['job']) for key in ('anchor','A','B')}
    jobs['A']['fullfield_start_pose'][2] += math.radians(.7)
    jobs['B']['circle_shift_x_m'] = old['job']['circle_shift_x_m']+.023
    for key in ('A','B'):
        jobs[key].update(id=f'T778_{key}',source_reset_id=f'T778_{key}',expected_initial120_sha256=None)
    trial_paths = [C.PROTOCOL, C.ROOT/'stage/runs/t699_matched_value/protocol.json',
                   C.DOC.parent/'t769/AUTHORIZATION.json', C.DOC.parent/'t771/AUTHORIZATION.json',
                   *(C.DOC.parent/f't{n}/AUTHORIZATION.json' for n in range(772,778))]
    scope = {}
    for path in trial_paths:
        trial = C.read(path)
        scope[str(path.relative_to(C.ROOT))] = {key:sorted(set(matching_jobs(trial,jobs[key]))) for key in ('A','B')}
    assert all(not matches for case in scope.values() for matches in case.values()), scope
    expected = {name:row['sha256'] for name,row in C.read(C.PREVIOUS/'INPUT_MANIFEST.json').items()}
    delta_path = C.ROOT/'stage/runs/t777_a_correction_distillation/candidate.npz'
    result_path = C.PREVIOUS/'RESULTS.json'
    parent = C.read(result_path)
    assert parent['verdict']=='GOAL' and parent['audit']['state']=='PASS'
    delta = dict(path=str(delta_path),sha256=parent['offline']['candidate_sha'])
    expected[str(delta_path)]=delta['sha256']
    for path in (result_path, C.PREVIOUS/'EVIDENCE_REMOTE_RECEIPT.json',
                 C.DOC/'PLAN.md', *trial_paths, *C.HERE.glob('*.py')):
        expected.setdefault(str(path),None)
    manifest = {}
    for name,want in sorted(expected.items()):
        stat = Path(name).stat()
        got = C.sha(name)
        assert want is None or want==got, name
        manifest[name] = dict(sha256=got, stat=[stat.st_size,stat.st_mtime_ns])
    used = C.used(C.ROOT/'stage/runs')
    own_bytes = 12_124_288
    admission_bytes = 10_683_731_148 + 39*2**20
    assert used+own_bytes+128*2**20 < admission_bytes
    now = time.time()
    stops = dict(preflight=now+110,main=now+370,audit=now+435,sync=now+650)
    ancestor = C.read(C.DOC.parent/'t773/AUTHORIZATION.json')
    authorization = {key:ancestor[key] for key in ('worker_cpus','stage_cpus','candidate')}
    authorization.update(id='T778_A_DISTILLATION_TRANSFER',epoch=now,user_source='继续推进实验',
       jobs=jobs, initial=old['fixed_reference']['initial'], delta=old['delta'], student_delta=delta, baseline=old['baseline_A'],
       fixed_reference=old['fixed_reference'],protected_successes=old['protected_successes'], phase_latest_stop=stops,
       absolute_learning_stop=stops['main'],absolute_native_stop=stops['main'],absolute_all_stop=stops['sync'],
       science_reserved=855,audit_reserved=40,transport_reserved=100,
       science_total=104865,audit_total=32450,physics_total=53453146,commands_total=2149,
       max_physics=512896,max_commands=19,max_records=8,new_fits=0,new_optimizers=0,
       max_asset_bytes_each_direction=13*2**20,record_bytes=1450000,metadata_bytes=512*1024,own_bytes=own_bytes,
       global_hard_bytes=10*2**30,admission_bytes=admission_bytes,outside_runs_at_authorization=used,
       prior_units=previous_units,units=units,automatic_successor=False)
    C.save(C.DOC/'RESET_EXPOSURE_CHECK.json',dict(config_matches=scope, no_fit_or_original_reset_overlap=True,
           scope='Named source, development panel, and parent protocol metadata. Local perturbations; not a cross-map claim.'))
    auth, lock = C.DOC/'AUTHORIZATION.json', C.DOC/'INPUT_MANIFEST.json'
    C.save(auth,authorization)
    C.save(lock,manifest)
    C.save(C.DOC/'REGISTERED.json',dict(state='REGISTERED_BEFORE_LAUNCH',authorization_sha256=C.sha(auth),
           input_manifest_sha256=C.sha(lock),input_count=len(manifest),units=units,prior_units_PID0=len(previous_units)))
    print(f'Locked {len(manifest)} inputs and registered four T778 units.')


if __name__=='__main__':
    main()
