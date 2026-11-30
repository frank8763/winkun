"""Register one main diagnostic, one independent reconstruction and backup."""
from pathlib import Path
import time

import t774_common as C


def main():
    assert not C.OUT.exists()
    previous = C.read(C.PARENT/'POST_FINALIZER_CHECK.json')
    units = [r['Id'] for r in previous['actual_units']]
    assert len(C.exited(units))==135
    C.resources()
    fresh = {k:f'stage-t774-{k}.service' for k in C.CAPS}
    C.exited(list(fresh.values()))
    previous_runs = C.ROOT/'stage/runs/t773_recovery_transfer'
    reports = {case: C.read(previous_runs/f'attempt_{i:02d}.json') for case,i in [('A',4),('B',1)]}
    expected = {file:row['sha256'] for file,row in C.read(C.PARENT/'INPUT_MANIFEST.json').items()}
    for row in reports.values():
        assert row['arm']=='base' and row['complete'] and row['collision']
        expected[row['path']] = row['sha256']
    for path in (C.PARENT/'AUTHORIZATION.json', C.PARENT/'A_SUPPORT_DIAGNOSIS_PROPOSAL.md',
                 previous_runs/'audit.json', previous_runs/'attempt_01.json',previous_runs/'attempt_04.json',
                 *C.HERE.glob('*.py')):
        expected.setdefault(str(path),None)
    manifest = {}
    for name,want in sorted(expected.items()):
        path = Path(name)
        stamp = path.stat()
        got = C.sha(path)
        assert want is None or want==got,name
        manifest[name] = dict(sha256=got,stat=[stamp.st_size,stamp.st_mtime_ns])
    used = C.used(C.ROOT/'stage/runs')
    own = 1048576
    base_line = 10683731148
    minimum = used+own+128*2**20-base_line+1
    admission = base_line + max(0, minimum)
    now = time.time()
    auth = dict(id='T774_A_SUPPORT_DIAGNOSIS',user_source='开始',epoch=now,
                phase_latest_stop=dict(main=now+100,audit=now+175,sync=now+330),
                fixed_caps=C.CAPS,zero_native=True,zero_optimizer=True,zero_fit=True,
                records=reports,prior_units=units,units=fresh,science_reserve_s=220,audit_reserve_s=40,
                conservative_science_total=102360,conservative_audit_total=32240,
                physics_total_unchanged=52235018,physics_commands_total_unchanged=2089,
                own_bytes=own,global_hard_bytes=10*2**30,admission_bytes=admission,
                temporary_admission_increase_bytes=minimum,runs_bytes_at_registration=used,
                status='REGISTERED_ONCE_NO_SUCCESSOR')
    a, lock = C.DOC/'AUTHORIZATION.json', C.DOC/'INPUT_MANIFEST.json'
    C.save(a,auth)
    C.save(lock,manifest)
    C.save(C.DOC/'REGISTERED.json',dict(authorization_sha256=C.sha(a),input_manifest_sha256=C.sha(lock),
           inputs=len(manifest),prior_units_exited=len(units),units=fresh))
    print('T774 input lock:',len(manifest),'admission delta:',minimum)


if __name__=='__main__':
    main()
