"""Register the one user-authorized T772 round before any native or fit."""
from pathlib import Path
import time

import t772_common as C


def main():
    assert not C.OUT.exists()
    old = C.read(C.PREVIOUS / 'AUTHORIZATION.json')
    past = C.read(C.PREVIOUS / 'POST_FINALIZER_CHECK.json')['actual_units']
    old_units = [row['Id'] for row in past]
    assert len(C.exited(old_units)) == 127
    C.resources()
    units = {mode:f'stage-t772-{mode}.service' for mode in C.CAPS}
    C.exited(list(units.values()))
    last_runs = C.ROOT / 'stage/runs/t771_sustained_feedback'
    teacher = C.read(last_runs / 'attempt_03.json')
    collision = C.read(last_runs / 'attempt_00.json')
    assert teacher['success'] and not teacher['collision'] and not teacher['boundary']
    assert collision['collision'] and collision['full_payload_digest'] == old['baseline']['full_payload_digest']
    expected = {path:row['sha256'] for path,row in C.read(C.PREVIOUS/'INPUT_MANIFEST.json').items()}
    p = C.read(C.PROTOCOL)
    for row in p['protected403_rows'] + p['novel_rows']:
        expected[row['path']] = row['sha256']
    cache_manifest = C.CACHE.with_name('DATA_MANIFEST.json')
    expected[str(C.CACHE)] = C.read(cache_manifest)['data_sha256']
    for row in (teacher, collision, old['candidate'], old['baseline']):
        expected[row['path']] = row['sha256']
    for path in (C.PROTOCOL, cache_manifest, C.ROOT/'run_stage.sh',
                 C.ROOT/'stage/experiments/completed_run_sync/sync.py',
                 *(C.ROOT/'stage/experiments/t771_sustained_feedback').glob('*.py'),
                 *C.HERE.glob('*.py')):
        expected.setdefault(str(path), None)
    manifest = {}
    for name, expected_hash in sorted(expected.items()):
        stamp = Path(name).stat()
        actual_hash = C.sha(name)
        assert expected_hash is None or actual_hash == expected_hash, name
        manifest[name] = dict(stat=[stamp.st_size, stamp.st_mtime_ns], sha256=actual_hash)
    run_bytes = C.used(C.ROOT/'stage/runs')
    own_bytes = 3_489_824
    admission_bytes = 10_683_731_148 + 14*2**20
    assert run_bytes + own_bytes + 128*2**20 < admission_bytes
    now = time.time()
    phases = dict(preflight=now+110, main=now+335, audit=now+505, sync=now+715)
    a = {key:old[key] for key in ('job','baseline','candidate','initial','worker_cpus','stage_cpus')}
    a.update(id='T772_AUTONOMOUS_RECOVERY', epoch=now,
             user_source='接着做 T772，先把预检跑完。确认候选改变了碰撞轨迹上的实际命令、旧任务也都保住了，再跑两次闭环，跑完告诉我结果。',
             teacher=teacher, collision_record=collision, units=units, prior_units=old_units,
             phase_latest_stop=phases, absolute_learning_stop=phases['main'],
             absolute_native_stop=phases['main'], absolute_all_stop=phases['sync'],
             science_reserved=825, audit_reserved=150, transport_reserved=120,
             science_total=101285, audit_total=32160, physics_total=51722122,
             commands_total=2070, max_physics=128224, max_commands=12,
             learner_closed_form=1, independent_closed_form=1, max_Actor_updates=0, max_Value_updates=0,
             record_bytes=1450000, metadata_bytes=524288, own_bytes=own_bytes,
             global_hard_bytes=10*2**30, admission_bytes=admission_bytes,
             base_admission_bytes=10683731148, outside_runs_at_authorization=run_bytes,
             no_successor=True)
    auth = C.DOC / 'AUTHORIZATION.json'
    manifest_path = C.DOC / 'INPUT_MANIFEST.json'
    C.save(auth, a)
    C.save(manifest_path, manifest)
    C.save(C.DOC/'REGISTERED.json',dict(state='REGISTERED_BEFORE_LAUNCH',
            authorization_sha256=C.sha(auth), input_manifest_sha256=C.sha(manifest_path),
            input_count=len(manifest), units=units, prior_units_PID0=len(old_units)))
    print(f'Registered {len(manifest)} immutable inputs and four bounded units.')


if __name__ == '__main__':
    main()
