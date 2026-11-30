"""Lock the A branches, parent model, retained evidence and bounded actions."""
from pathlib import Path
import time
import t779_common as C


def main():
    assert not C.OUT.exists()
    old=C.read(C.PARENT/'POST_FINALIZER_CHECK.json')
    prior=[r['Id'] for r in old['actual_units']]
    assert len(C.exited(prior))==154 and old['backup_complete']
    C.resources()
    units={mode:f'stage-t779-{mode}.service' for mode in C.CAPS}
    C.exited(list(units.values()))
    a=C.read(C.PARENT/'AUTHORIZATION.json')
    runs=C.ROOT/'stage/runs'
    current=runs/'t778_a_distillation_transfer'
    reference=C.read(current/'attempt_06.json')
    earlier_a=C.read(runs/'t777_a_correction_distillation/attempt_01.json')
    earlier_b=C.read(current/'attempt_02.json')
    assert reference['arm']=='student' and reference['case']=='A' and reference['collision']
    assert earlier_a['success'] and earlier_b['success']
    expected={name:row['sha256'] for name,row in C.read(C.PARENT/'INPUT_MANIFEST.json').items()}
    for row in (reference,earlier_a,earlier_b):
        expected[row['path']]=row['sha256']
    for f in (C.PARENT/'A_PRIME_CORRECTION_QUALIFICATION_PROPOSAL.md',C.PARENT/'RESULTS.json',
              C.PARENT/'AUTHORIZATION.json',*C.HERE.glob('*.py')):
        expected.setdefault(str(f),None)
    manifest={}
    for name,want in sorted(expected.items()):
        f=Path(name);st=f.stat();got=C.sha(f)
        assert want is None or want==got,name
        manifest[name]=dict(sha256=got,stat=[st.st_size,st.st_mtime_ns])
    used=C.used(runs)
    own,admission=6324288,10683731148+36*2**20
    assert used+own+128*2**20<admission
    now=time.time()
    stops=dict(preflight=now+100,main=now+245,audit=now+305,sync=now+455)
    auth=dict(id='T779_APRIME_FEEDBACK',epoch=now,user_source='按这个方案开始。先确认 84,451 行保护命令逐位保持、四次运行的前 100 个物理步一致，再跑完对照。',
          units=units,prior_units=prior,phase_latest_stop=stops,
          absolute_all_stop=stops['sync'],absolute_native_stop=stops['main'],
          job=a['jobs']['A'],a_prime_reference=reference,prior_A_success=earlier_a,prior_B_success=earlier_b,
          pre_suffix_barrier=100,max_asset_bytes_each_direction=13*2**20,
          max_physics=256448,max_commands=14,record_bytes=1450000,own_bytes=own,
          global_hard_bytes=10*2**30,admission_bytes=admission,runs_at_start=used,
          science_reserve_s=535,audit_reserve_s=35,transport_reserve_s=100,
          science_total=105400,audit_total=32485,physics_total=53709594,commands_total=2163,
          new_fit=0,new_optimizer=0,no_successor=True)
    af,lock=C.DOC/'AUTHORIZATION.json',C.DOC/'INPUT_MANIFEST.json'
    C.save(af,auth);C.save(lock,manifest)
    C.save(C.DOC/'REGISTERED.json',dict(authorization_sha256=C.sha(af), input_manifest_sha256=C.sha(lock),
          input_count=len(manifest),units=units,prior_units_PID0=len(prior)))
    print('Locked',len(manifest),'inputs.')


if __name__=='__main__':
    main()
