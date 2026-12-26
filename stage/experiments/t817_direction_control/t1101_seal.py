"""Read all originals twice and check registrations, service retirement and attribution."""
import hashlib,os,fcntl,re,shutil
from pathlib import Path
from t1093_gpu import smi
import t1091_r1_exporter as x
S=x.RUNS/'t1100_timing'
Q=x.RUNS/'t1099_value_r2'
O=x.RUNS/'t1101_contrast'
F=x.RUNS/'t1099_value'
def retired(d):
    f=Path('/proc')/str(d['pid'])/'stat'
    assert not f.exists() or f.read_text().rsplit(')',1)[1].split()[19]!=str(d['ticks'])
def run(g):
    files=set()
    assert x.read(S/'cold/RESULT.json')['status']=='PASS'
    assert x.read(O/'INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
    for p,k in [(Q/'REGISTRATION.json','inputs'),(F/'REGISTRATION.json','inputs'),(Q/'FROZEN.json','models'),
                (S/'REGISTRATION.json','sources'),(S/'cold/AUTH.json','pins'),(O/'REGISTRATION.json','inputs')]:
        for key,h in x.read(p)[k].items():
            g.check();f=x.ROOT/key
            assert x.sha(f)==h,(f,h)
            files.add(f)
    for k,h in x.read(O/'INDEPENDENT.json')['inputs'].items():assert x.sha(O/k)==h
    for k,h in x.read(O/'INDEPENDENT.json')['sources'].items():assert x.sha(x.HERE/k)==h
    assert x.sha(x.HERE/'t1101_gpu.py')==x.read(O/'ATTRIBUTION.json')['source']
    for doc in [x.DOC/'T1101_REPORT.md']:
        for k in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if k.endswith('LOCAL_READBACK.json'):continue
            assert (doc.parent/k).resolve().exists(),k
    ids=[];idx=[]
    for folder in [S,Q,F,O]:
        for p in folder.rglob('*'):
            if not p.is_file():continue
            assert not p.is_symlink()
            files.add(p)
            if p.name=='START.json':d=x.read(p);retired(d);ids.append(d)
    assert len(ids)==34
    for p in [F/'REGISTRATION.json',Q/'REGISTRATION.json',Q/'FROZEN.json',Q/'END.json',
              S/'REGISTRATION.json',S/'cold/AUTH.json',O/'REGISTRATION.json',O/'RESULT.json',O/'INDEPENDENT.json',O/'ATTRIBUTION.json']:
        d=x.read(p);retired(d);idx.append(str(d['pid']))
    for p in [S/'zero/RESOURCE.json',S/'verify/RESOURCE.json']:retired(x.read(p)['parent'])
    for pat in ['t1099*','t1100*','t1101*']:
        files.update(f for f in x.HERE.glob(pat) if f.is_file())
        files.update(f for f in x.DOC.glob(pat.upper()) if f.is_file())
    res=[]
    for d in [S/'physical',S/'cold/fresh']:
        a=x.read(d/'SAMPLING.json')
        assert a['ledger_sha256']==x.sha(d/'ISOLATION.jsonl')
        assert a['cpus']==list(range(8,16))+list(range(24,32))
        events=[__import__('json').loads(l) for l in (d/'ISOLATION.jsonl').read_text().splitlines()]
        a['max_individual_pause_s']=max([e['elapsed_ns']*1.e-9 for e in events if e['event']=='continue_sent']+[0])
        assert a['pauses']==a['resumes']+sum(e['event']=='exit_during_stop' for e in events)
        assert len([e for e in events if e['event']=='exit' and e['code']==0])==16
        res.append(a)
    log=O/'SHA256.txt'
    with log.open('x') as f:
        for p in sorted(files):
            g.check();f.write(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
    count=0
    for row in log.read_text().splitlines():
        h,k=row.split('  ',1)
        g.check();assert hashlib.sha256((x.ROOT/k).read_bytes()).hexdigest()==h
        count+=1
    assert count==len(files)
    size={d.name:sum(p.stat().st_size for p in d.rglob('*') if p.is_file()) for d in [S,Q,F,O]}
    assert size[S.name]<2**30 and sum(size.values())+65536<2**30 and size[Q.name]+size[F.name]<64*2**20 and size[O.name]<64*2**20
    gpu=sorted(set(smi('compute-apps=pid').split())&set(idx))
    assert not gpu
    receipt=dict(status='PASS_LOCAL_READBACK',files=count,sha256_list=x.sha(log),bytes_before_receipt=size,registered_stage_pids_retired=len(ids),
       resources=res,stage_gpu_pids_active=gpu,actor_updates=0,actor_optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',
       decision='NO-GO',seal_guard=g.stats())
    x.write(O/'LOCAL_READBACK.json',receipt)
    assert x.read(O/'LOCAL_READBACK.json')==receipt
    print(count,size,x.sha(log),x.sha(O/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(x.Guard())
