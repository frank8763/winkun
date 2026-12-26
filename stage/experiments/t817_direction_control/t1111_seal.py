import re,hashlib,time,traceback,fcntl
from pathlib import Path
import t1091_r1_exporter as x
from t1093_gpu import smi
S=x.RUNS/'t1111_early';O=S/'analysis';report=x.DOC/'T1111_REPORT.md'
def main(g):
    assert not (O/'SHA256.txt').exists() and not (O/'LOCAL_READBACK.json').exists()
    for k in ['RESULT.json','CASES.json','PAIRS.json','INDEPENDENT.json','PLAN.json']:
        assert (O/k).exists()
    ind=x.read(O/'INDEPENDENT.json');cold=x.read(S/'cold/RESULT.json');res=x.read(O/'RESULT.json')
    assert ind['status']=='PASS_RECOMPUTATION' and cold['status']=='PASS' and res['engineering']=='FAIL'
    assert cold['actor_updates']==0 and cold['optimizer_steps']==0 and ind['engineering']=='FAIL'
    assert cold['steps']==x.read(S/'physical/END.json')['steps'] and cold['episodes']==160
    files=set()
    for p in S.rglob('*'):
        if p.is_file(): assert not p.is_symlink();files.add(p)
    for p in [x.HERE/'t1111_early.py',x.HERE/'t1111_cold.py',x.HERE/'t1111_run.sh',x.HERE/'t1111_score.py',x.HERE/'t1111_audit.py',x.HERE/'t1111_seal.py',x.DOC/'T1111_EARLY_PROTOCOL.md',report]:
        files.add(p)
    for k,h in ind.get('inputs',{}).items():
        assert x.sha(x.ROOT/k)==h;files.add(x.ROOT/k)
    for k,h in x.read(O/'PLAN.json')['inputs'].items():
        assert x.sha(x.ROOT/k)==h;files.add(x.ROOT/k)
    for dest in re.findall(r'\]\(([^)]+)\)',report.read_text()):
        p=(report.parent/dest).resolve(); assert p.is_relative_to(x.ROOT) and (p.exists() or p.name in ('SHA256.txt','LOCAL_READBACK.json')),dest
    assert all((S/'cold'/z/'SAMPLING.json').exists() for z in ['fresh'])
    for z in ['physical','cold/fresh']:
        r=x.read(S/z/'SAMPLING.json')
        assert r['cpus']==list(range(8,16))+list(range(24,32)) and r['pauses']==r['resumes'] and r['overlap_samples']==r['pauses']
    for p in [S/'REGISTRATION.json',S/'cold/AUTH.json',S/'physical/START.json',S/'cold/fresh/START.json']:
        if p.exists():
            d=x.read(p)
            if 'pid' in d and 'ticks' in d:
                proc=Path('/proc')/str(d['pid'])/'stat'
                assert not proc.exists() or int(proc.read_text().rsplit(')',1)[1].split()[19])!=int(d['ticks'])
    manifest=O/'SHA256.txt'
    with manifest.open('x') as f:
        for p in sorted(files):f.write(x.sha(p)+'  '+str(p.relative_to(x.ROOT))+'\n')
    lines=manifest.read_text().splitlines()
    for l in lines:
        h,k=l.split('  ',1);assert h==hashlib.sha256((x.ROOT/k).read_bytes()).hexdigest()
    running=set(smi('compute-apps=pid').split())
    receipt=dict(status='PASS_LOCAL_READBACK',files=len(lines),sha256_list=x.sha(manifest),physical_steps=cold['steps'],episodes=cold['episodes'],actor_updates=0,actor_optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',decision='NO-GO',remote='NOT_VERIFIED',gpu_running=sorted(running),resources=ind['resources'])
    x.write(O/'LOCAL_READBACK.json',receipt);assert x.read(O/'LOCAL_READBACK.json')==receipt
    print(len(lines),x.sha(manifest),x.sha(O/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main(x.Guard())
        except Exception:
            x.write(O/f'SEAL_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()));raise
