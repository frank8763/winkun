"""Lock the two perturbations, the parent evidence and four one-shot actions."""
import copy
import math
import time
from pathlib import Path

import t773_common as C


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
    assert len(C.exited(previous_units)) == 131 and final['backup_complete']
    C.resources()
    units = {k:f'stage-t773-{k}.service' for k in C.CAPS}
    C.exited(list(units.values()))
    jobs = {key:copy.deepcopy(old['job']) for key in ('anchor','A','B')}
    jobs['A']['fullfield_start_pose'][2] += math.radians(.7)
    jobs['B']['circle_shift_x_m'] = .623
    for key in ('A','B'):
        jobs[key].update(id=f'T773_{key}',source_reset_id=f'T773_{key}',expected_initial120_sha256=None)
    trial_paths = [C.PROTOCOL, C.ROOT/'stage/runs/t699_matched_value/protocol.json',
                   C.DOC.parent/'t769/AUTHORIZATION.json', C.DOC.parent/'t771/AUTHORIZATION.json',
                   C.PREVIOUS/'AUTHORIZATION.json']
    scope = {}
    for path in trial_paths:
        trial = C.read(path)
        scope[str(path.relative_to(C.ROOT))] = {key:sorted(set(matching_jobs(trial,jobs[key]))) for key in ('A','B')}
    assert all(not matches for case in scope.values() for matches in case.values()), scope
    expected = {name:row['sha256'] for name,row in C.read(C.PREVIOUS/'INPUT_MANIFEST.json').items()}
    delta_path = C.ROOT/'stage/runs/t772_autonomous_recovery/candidate.npz'
    result_path = C.PREVIOUS/'RESULTS.json'
    delta = dict(path=str(delta_path),sha256=C.read(result_path)['offline']['candidate_sha'])
    expected[str(delta_path)]=delta['sha256']
    for path in (result_path, C.PREVIOUS/'EVIDENCE_REMOTE_RECEIPT.json', C.DOC.parent/'T772_MINIMAL_TRANSFER_PROPOSAL.md',
                 C.DOC.parent/'T772_TRANSFER_PRIMARY_REVIEW.md', *trial_paths, *C.HERE.glob('*.py')):
        expected.setdefault(str(path),None)
    manifest = {}
    for name,want in sorted(expected.items()):
        stat = Path(name).stat()
        got = C.sha(name)
        assert want is None or want==got, name
        manifest[name] = dict(sha256=got, stat=[stat.st_size,stat.st_mtime_ns])
    used = C.used(C.ROOT/'stage/runs')
    own_bytes = 12_124_288
    admission_bytes = 10_683_731_148 + 24*2**20
    assert used+own_bytes+128*2**20 < admission_bytes
    now = time.time()
    stops = dict(preflight=now+110,main=now+370,audit=now+435,sync=now+610)
    authorization = {key:old[key] for key in ('baseline','candidate','initial','teacher','worker_cpus','stage_cpus')}
    authorization.update(id='T773_RECOVERY_TRANSFER',epoch=now,user_source='开始跑吧',
       jobs=jobs, delta=delta, phase_latest_stop=stops,
       absolute_learning_stop=stops['main'],absolute_native_stop=stops['main'],absolute_all_stop=stops['sync'],
       science_reserved=855,audit_reserved=40,transport_reserved=75,
       science_total=102140,audit_total=32200,physics_total=52235018,commands_total=2089,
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
    print(f'Locked {len(manifest)} inputs and registered four T773 units.')


if __name__=='__main__':
    main()
