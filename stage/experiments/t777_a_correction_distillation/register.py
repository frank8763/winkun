"""Lock the A branches, parent model, retained evidence and bounded actions."""
from pathlib import Path
import time
import t777_common as C


def main():
    assert not C.OUT.exists()
    old=C.read(C.PARENT/'POST_FINALIZER_CHECK.json')
    prior=[r['Id'] for r in old['actual_units']]
    assert len(C.exited(prior))==146
    C.resources()
    units={mode:f'stage-t777-{mode}.service' for mode in C.CAPS}
    C.exited(list(units.values()))
    a=C.read(C.PARENT/'AUTHORIZATION.json')
    runs=C.ROOT/'stage/runs'
    prior_runs=runs/'t776_a_sustained_feedback'
    reference=C.read(prior_runs/'attempt_01.json')
    assert reference['success'] and reference['arm']=='fixed'
    gate=dict(path=str(prior_runs/'gate.json'),sha256=C.read(prior_runs/'preflight.json')['gate_sha'])
    expected={name:row['sha256'] for name,row in C.read(C.PARENT/'INPUT_MANIFEST.json').items()}
    for row in (reference,gate):
        expected[row['path']]=row['sha256']
    for f in (C.PARENT/'A_FIXED_CORRECTION_DISTILLATION_PROPOSAL.md',C.PARENT/'RESULTS.json',
              C.PARENT/'AUTHORIZATION.json',*C.HERE.glob('*.py')):
        expected.setdefault(str(f),None)
    manifest={}
    for name,want in sorted(expected.items()):
        f=Path(name);st=f.stat();got=C.sha(f)
        assert want is None or want==got,name
        manifest[name]=dict(sha256=got,stat=[st.st_size,st.st_mtime_ns])
    used=C.used(runs)
    own,admission=4874288,10683731148+27*2**20
    assert used+own+128*2**20<admission
    now=time.time()
    stops=dict(preflight=now+85,main=now+285,audit=now+410,sync=now+550)
    auth=dict(id='T777_A_CORRECTION_DISTILLATION',epoch=now,user_source='按这个方案开始。先确认旧任务逐位保持、学生在 A 的碰撞轨迹上确实改变了实际命令，再跑一次教师和两次学生。',
          units=units,prior_units=prior,phase_latest_stop=stops,
          absolute_all_stop=stops['sync'],absolute_native_stop=stops['main'],
          job=a['job'],baseline_A=a['baseline_A'],protected_successes=a['protected_successes'],delta=a['delta'],
          fixed_reference=reference,parent_gate=gate,
          max_physics=192336,max_commands=13,record_bytes=1450000,own_bytes=own,
          global_hard_bytes=10*2**30,admission_bytes=admission,runs_at_start=used,
          science_reserve_s=590,audit_reserve_s=110,transport_reserve_s=90,
          science_total=104010,audit_total=32410,physics_total=52940250,commands_total=2130,
          closed_form_per_role=1,new_optimizer=0,no_successor=True)
    af,lock=C.DOC/'AUTHORIZATION.json',C.DOC/'INPUT_MANIFEST.json'
    C.save(af,auth);C.save(lock,manifest)
    C.save(C.DOC/'REGISTERED.json',dict(authorization_sha256=C.sha(af), input_manifest_sha256=C.sha(lock),
          input_count=len(manifest),units=units,prior_units_PID0=len(prior)))
    print('Locked',len(manifest),'inputs.')


if __name__=='__main__':
    main()
