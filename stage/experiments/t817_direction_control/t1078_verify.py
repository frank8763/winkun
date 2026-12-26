"""Read-only verification of the three original services and their frozen forecasts."""
import fcntl, os, time, json, sys
from t1071_reader import guard,_sha,_receipt,_retired,read,write,R,D,E,workers,s,t
from t1074_resources import ledger
from t1076_develop import gpu_check
P=R/'t1078_paper'
F=R/'t1076_residual'
G=R/'t1077_accumulation'
W=R/'t1078_wheel'
OLD=R/'t1074_separate'
PIN=[(F,'T1076_RESIDUAL','cb98cebf5229e5c363d99f450ebdbbb19ea5473e311fd7cc7f6286e64778a035','8e99429606ab2147de5bcec83fe2d46e9fb64dafd474e3862963f24cf36012bd'),
     (G,'T1077_ACCUMULATION','5be2af8bf8b4db389c10d93a34528a4b3d11a9674023b37292e7a4ca598fc6a8','f273ebd91246faf0e5b94473e91b5a771734a7a9aaafa191eaa547bd217616c5'),
     (W,'T1078_WHEEL','a89e85c8c13a2b0df2200751dc2d95a7a6fec66ac7d66df4ea2f3cc5f1570422','37af3367a4b46ff94c7ee21d46eeadb4ad3024566b8d9367ccaffdfdab688c42')]

def check():
    result={}
    for folder,name,a,b in PIN:
        guard()
        auth=D/(name+'_AUTHORIZATION.json')
        assert _sha(auth)==a and _sha(folder/'LOCAL_READBACK.json')==b
        u=read(auth)
        assert _retired(u['service_pid'],u['service_ticks'])
        assert workers.topology()==u['cpus'] and u['physics']==u['actor_updates']==u['optimizer_steps']==0
        s.leases.verify_inputs(u)
        r=_receipt(folder,auth,guard)
        assert r['bytes']<u['bytes_max']
        audit=read(folder/'audit/RESULT.json')
        assert audit['state']=='AUDIT_PASS' and not list(folder.rglob('FAIL*'))
        for k,v in audit['ledger'].items():
            assert ledger(folder/k,read(folder/k/'SAMPLING.json'))==v and v['workers']==16
        starts=list(folder.rglob('START.json'))
        for p in starts:
            z=read(p)
            assert z['auth']==a and _retired(z['pid'],z['ticks']) and read(p.parent/'END.json')['state']=='PASS'
        result[name]=dict(**r,starts=len(starts),inputs=len(u['inputs']),
            samples=sum(v['samples'] for v in audit['ledger'].values()),
            overlap=sum(v['overlap_samples'] for v in audit['ledger'].values()))
    assert read(F/'audit/RESULT.json')['go_new_layout']==False
    return result

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rec=check()
        assert not P.exists()
        P.mkdir()
        write(P/'VERIFY_START.json',dict(start=time.time_ns(),originals=rec,
             script_sha=_sha(E/'t1078_verify.py'),mode='frozen results only',fit=0,physics=0,actor_updates=0))
        guard()
        gpu=gpu_check(read(F/'solve/RESULT.json'))
        guard()
        write(P/'VERIFY_END.json',dict(gpu=gpu,initial_gpu=read(F/'freeze/RESULT.json')['gpu'],
               state='READBACK_PASS',originals=rec,ns=time.time_ns()))
        print(rec,gpu)
