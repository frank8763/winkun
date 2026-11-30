import time
from pathlib import Path
import t781_common as C

def main():
    assert not (C.DOC/'REGISTERED.json').exists()
    old=C.read(C.DOC.parent/'t780/POST_SCIENCE_CHECK.json')
    assert len(old['actual_units'])==163
    oldauth=C.read(C.DOC.parent/'t780/AUTHORIZATION.json')
    prior=oldauth['prior_units']+list(oldauth['units'].values())+['stage-t780-main-remainder.service']
    C.exited(prior); C.resources()
    units={'main':'stage-t781-main.service','audit':'stage-t781-audit.service'}
    C.exited(list(units.values()))
    expected={n:x['sha256'] for n,x in C.read(C.DOC.parent/'t780/RECOVERY_INPUT_MANIFEST.json').items()}
    for p in C.HERE.glob('*.py'): expected.setdefault(str(p),None)
    expected.setdefault(str(C.DOC.parent/'t780/RESULTS.json'),None)
    expected.setdefault(str(C.DOC.parent/'t780/RESULTS.md'),None)
    manifest={}
    for n,w in sorted(expected.items()):
        f=Path(n); st=f.stat(); got=C.sha(f)
        assert w is None or got==w,n
        manifest[n]={'sha256':got,'stat':[st.st_size,st.st_mtime_ns]}
    now=time.time()
    auth=dict(id='T781_QUERY_GATE_OVERNIGHT',user_source='继续通宵，多CPU多支线，先完成异历史零物理门，不自动进入原生。',units=units,prior_units=prior,preparation_start=now,absolute_all_stop=now+7200,main_stop=now+900,audit_stop=now+900,own_bytes=3*2**20,global_hard_bytes=10*2**30,admission_bytes=10721479884,runs_at_start=C.used(C.ROOT/'stage/runs'),science_reserve_s=480,audit_reserve_s=240,transport_reserve_s=90,science_total=106310,audit_total=32855,physics_total=53709594,commands_total=2163,new_physics=0,new_native_commands=0,new_optimizer=0,new_backward=0,closed_form_per_role=1,independent_closed_form=1,no_successor=True,locked_queries=[17,5],block_plan={'main':[32,256],'audit':[29,193]},phase_cpu_contract='CPU8..15 only after live no-overlap check')
    C.save(C.DOC/'AUTHORIZATION.json',auth)
    C.save(C.DOC/'INPUT_MANIFEST.json',manifest)
    C.save(C.DOC/'REGISTERED.json',dict(authorization_sha256=C.sha(C.DOC/'AUTHORIZATION.json'),input_manifest_sha256=C.sha(C.DOC/'INPUT_MANIFEST.json'),input_count=len(manifest),units=units,prior_units_PID0=len(prior)))
    print('registered',len(manifest),flush=True)
if __name__=='__main__': main()
