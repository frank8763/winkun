"""Register only after actual new preflight; no expired root is modified."""
import json
import subprocess
import time
import t763_common as C

def register():
    C.guard(True,True)
    assert not (C.OUT/'protocol.json').exists()
    pre=C.read(C.DOC/'PREFLIGHT.json');assert pre['state']=='PASS'
    for unit in C.read(C.WEEK/'REGISTERED_UNITS.json')['units']:
        result=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True)
        assert 'MainPID=0' in result and 'ActiveState=inactive' in result,unit
    for unit in ['stage-t763-preflight.service','stage-t763-preflight-import-repair.service']:
        result=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True)
        assert 'MainPID=0' in result and 'ActiveState=inactive' in result,unit
    auth=C.read(C.DOC/'AUTHORIZATION.json')
    p=C.read(C.HERE/'prepared.json');now=time.time()
    assert now+18000+5000+60<p['absolute_learning_stop']
    p.update(registration_epoch=now,action_main_seconds=18000,action_audit_seconds=5000,
             absolute_learning_stop=min(p['absolute_learning_stop'],now+24000),
             absolute_native_stop=min(p['absolute_native_stop'],now+18000),
             absolute_all_stop=min(p['absolute_all_stop'],now+24200),preflight=pre)
    # The more restrictive native action cutoff also applies inside the worker.
    p['native_stop_epoch']=p['absolute_native_stop']
    auth['state']='REGISTERED_PREFLIGHT_PASS'
    C.save(C.DOC/'AUTHORIZATION.json',auth)
    prior=C.read(C.ROOT/'stage/experiments/t761_shared_native_transfer/inputs.json')
    files={row[0]:row[1] for row in prior}
    for path in list(C.HERE.rglob('*.py'))+[C.HERE/'prepared.json',C.DOC/'AUTHORIZATION.json',
            C.DOC/'PREFLIGHT.json',C.DOC/'PLAN.json',C.DOC/'METHOD_CONTRACT.md',
            C.EXT/'AUTHORIZATION.json',C.ROOT/'stage/experiments/weekend_20261127_29_restart/monday_deadline.py']:
        files[str(path)]=C.sha(path)
    entries=[]
    for path,digest in sorted(files.items()):
        assert C.sha(path)==digest,path
        st=C.Path(path).stat();entries.append([path,digest,st.st_size,st.st_mtime_ns])
    C.save(C.HERE/'inputs.json',entries)
    p['input_manifest_sha256']=C.sha(C.HERE/'inputs.json')
    C.save(C.HERE/'protocol.json',p);C.save(C.OUT/'protocol.json',p)
    registry=C.read(C.EXT/'STUDY_REGISTRY.json')
    registry['studies'][0].update(state='REGISTERED_PREFLIGHT_PASS',registration_epoch=now)
    C.save(C.EXT/'STUDY_REGISTRY.json',registry)
    # The original registry gains only new unit names; original root cutoffs/costs remain untouched.
    units=C.read(C.WEEK/'REGISTERED_UNITS.json')
    units['units']+= [x for x in C.read(C.EXT/'REGISTERED_UNITS.json')['units'] if x not in units['units']]
    C.save(C.WEEK/'REGISTERED_UNITS.json',units)
    C.guard(full=True)
    C.save(C.DOC/'REGISTERED.json',dict(state='REGISTERED_NOT_LAUNCHED',epoch=time.time(),
        input_count=len(entries),input_SHA_mismatch=0,preflight_native=0,
        Actor_preparation_each=2,Value_preparation_each=2,old_roots_unchanged=True,
        combined_science_reservation=68940,combined_audit_reservation=26880,
        combined_Actor_per_role_cap=51,combined_Value_per_role_cap=34,
        global_admission_remaining_after_own_bound_and_margin=551206))

if __name__=='__main__':register()
