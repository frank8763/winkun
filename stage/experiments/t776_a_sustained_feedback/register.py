"""Lock the A branches, parent model, retained evidence and bounded actions."""
from pathlib import Path
import time
import t776_common as C


def main():
    assert not C.OUT.exists()
    old=C.read(C.PARENT/'POST_FINALIZER_CHECK.json')
    prior=[r['Id'] for r in old['actual_units']]
    assert len(C.exited(prior))==142
    C.resources()
    units={mode:f'stage-t776-{mode}.service' for mode in C.CAPS}
    C.exited(list(units.values()))
    a=C.read(C.PARENT/'AUTHORIZATION.json')
    runs=C.ROOT/'stage/runs'
    prior_runs=runs/'t775_a_second_decision'
    reference=C.read(prior_runs/'attempt_02.json')
    assert reference['collision'] and reference['arm']=='turn'
    gate=dict(path=str(prior_runs/'gate.json'),sha256=C.read(prior_runs/'preflight.json')['gate_sha'])
    expected={name:row['sha256'] for name,row in C.read(C.PARENT/'INPUT_MANIFEST.json').items()}
    for row in (reference,gate):
        expected[row['path']]=row['sha256']
    for f in (C.PARENT/'A_SUSTAINED_CORRECTION_PROPOSAL.md',C.PARENT/'RESULTS.json',
              C.PARENT/'AUTHORIZATION.json',*C.HERE.glob('*.py')):
        expected.setdefault(str(f),None)
    manifest={}
    for name,want in sorted(expected.items()):
        f=Path(name);st=f.stat();got=C.sha(f)
        assert want is None or want==got,name
        manifest[name]=dict(sha256=got,stat=[st.st_size,st.st_mtime_ns])
    used=C.used(runs)
    own,admission=6324288,10683731148+26*2**20
    assert used+own+128*2**20<admission
    now=time.time()
    stops=dict(preflight=now+85,main=now+225,audit=now+270,sync=now+410)
    auth=dict(id='T776_A_SUSTAINED_FEEDBACK',epoch=now,user_source='按这个方案开始。先确认旧任务逐位保持、四次运行的前 200 个物理步一致，再跑完对照。',
          units=units,prior_units=prior,phase_latest_stop=stops,
          absolute_all_stop=stops['sync'],absolute_native_stop=stops['main'],
          job=a['job'],baseline_A=a['baseline_A'],protected_successes=a['protected_successes'],delta=a['delta'],
          short_reference=reference,prior_gate=gate,pre_suffix_barrier=200,
          max_physics=256448,max_commands=14,record_bytes=1450000,own_bytes=own,
          global_hard_bytes=10*2**30,admission_bytes=admission,runs_at_start=used,
          science_reserve_s=530,audit_reserve_s=30,transport_reserve_s=90,
          science_total=103420,audit_total=32300,physics_total=52747914,commands_total=2117,
          new_fit=0,new_optimizer=0,no_successor=True)
    af,lock=C.DOC/'AUTHORIZATION.json',C.DOC/'INPUT_MANIFEST.json'
    C.save(af,auth);C.save(lock,manifest)
    C.save(C.DOC/'REGISTERED.json',dict(authorization_sha256=C.sha(af), input_manifest_sha256=C.sha(lock),
          input_count=len(manifest),units=units,prior_units_PID0=len(prior)))
    print('Locked',len(manifest),'inputs.')


if __name__=='__main__':
    main()
