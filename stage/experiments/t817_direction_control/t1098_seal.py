"""One local seal, including the failed audit and all new physical archives."""
from pathlib import Path
import re,os,fcntl,hashlib,math,shutil,subprocess
import t1091_r1_exporter as x
from t1098_data import O,S,D
from t1096_cold import OLD,LEG
from t1093_gpu import smi
def retired(meta):
    p=Path('/proc')/str(meta['pid'])/'stat'
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(meta['ticks'])
def main(g):
    assert not (O/'LOCAL_READBACK.json').exists()
    a=x.read(O/'INDEPENDENT.json')
    assert a['status']=='PASS_RECOMPUTATION' and a['decision']=='NO-GO'
    for key,h in a['inputs'].items():assert x.sha(O/key)==h
    assert x.sha(x.HERE/'t1098_independent.py')==a['source']
    assert x.read(O/'PAIR_RECROSS.json')['diagnosis']==x.sha(O/'DIAGNOSIS.json')
    report=x.DOC/'T1098_GATE_REPORT.md'
    for dest in re.findall(r'\]\(([^)]+)\)',report.read_text()):
        if dest.endswith('/LOCAL_READBACK.json'):continue
        assert (report.parent/dest).resolve().exists(),dest
    files=set()
    jobs=[]
    for source in [OLD,S,O]:
        for p in source.rglob('*'):
            if p.is_file():
                assert not p.is_symlink()
                files.add(p)
                if p.name=='START.json':
                    m=x.read(p)
                    retired(m)
                    jobs.append(m)
    for p in [S/'zero/RESOURCE.json',S/'verify/RESOURCE.json']:
        retired(x.read(p)['parent'])
    for p in [O/'risk/FROZEN.json',O/'q/FROZEN.json',O/'risk/CALIBRATION.json',O/'score/RESULT.json',O/'INDEPENDENT.json']:
        retired(x.read(p))
    for auth in [OLD/'cold_r2/AUTH.json',S/'cold/AUTH.json',S/'REGISTRATION.json']:
        d=x.read(auth)
        for k,h in d.get('pins',d.get('sources',{})).items():
            g.check()
            f=x.ROOT/k
            assert x.sha(f)==h,k
            files.add(f)
    for row in (OLD/'geometry_audit_fixed/SHA256.txt').read_text().splitlines():
        p,h=row.rsplit(' ',1)
        assert x.sha(Path(p))==h
    for pat in ['t1096*','t1097*','t1098*']:
        files.update(p for p in x.HERE.glob(pat) if p.is_file())
        files.update(p for p in x.DOC.glob(pat.upper()) if p.is_file())
    stages=[OLD/'cold_r2/legacy',S/'physical',S/'cold/fresh']
    resources=[]
    for stage in stages:
        r=x.read(stage/'SAMPLING.json')
        assert r['ledger_sha256']==x.sha(stage/'ISOLATION.jsonl') and r['pauses']==r['resumes']
        assert r['cpus']==list(range(8,16))+list(range(24,32))
        resources.append(r)
    assert len(jobs)==51
    manifest=O/'SHA256.txt'
    with manifest.open('x') as stream:
        for p in sorted(files):
            g.check()
            stream.write(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
    c=0
    for line in manifest.read_text().splitlines():
        g.check()
        h,k=line.split('  ',1)
        assert hashlib.sha256((x.ROOT/k).read_bytes()).hexdigest()==h
        c+=1
    size=sum(f.stat().st_size for src in [S,O,OLD] for f in src.rglob('*') if f.is_file())
    assert size+65536<2**30 and c==len(files)
    receipt=dict(status='PASS_LOCAL_READBACK',files=c,sha256_list=x.sha(manifest),bytes_before_receipt=size,limit=2**30,
       registered_stage_pids_retired=len(jobs),resources=resources,failed_first_audit_dynamic_isolation='NOT_RECORDED',
       stage_gpu_processes_still_running=[k for k in smi('compute-apps=pid').split() if k in {str(x.read(O/r/'FROZEN.json')['pid']) for r in ('q','risk')}],
       trained_heads=dict(risk_adam=1000,q_irls=24),actor_updates=0,actor_optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',
       remote='NOT_VERIFIED',decision='NO-GO',gpu_used_by_fit=True,seal_guard=g.stats())
    assert not receipt['stage_gpu_processes_still_running']
    x.write(O/'LOCAL_READBACK.json',receipt)
    assert x.read(O/'LOCAL_READBACK.json')==receipt
    print(c,size,x.sha(manifest),x.sha(O/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(x.Guard())
