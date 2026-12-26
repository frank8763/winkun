"""Seal only the current evidence tranche, with second-pass SHA and retired Stage identity checks."""
import re,os,time,json,fcntl,hashlib,traceback,collections
from pathlib import Path
import t1091_r1_exporter as x
from t1093_gpu import smi
roots=[x.RUNS/k for k in ['t1104_decompose','t1105_release','t1106_audit','t1107_transfer','t1108_support','t1109_fork','t1110_natural']]
O=roots[-1]/'analysis'
def main(g):
    files=set();ident=set();resources={};phys=0;episodes=0;manifest=O/'SHA256.txt';receipt=O/'LOCAL_READBACK.json'
    assert not manifest.exists() and not receipt.exists()
    def retired(m):
        pid=m['pid'];t=int(m['ticks']);p=Path('/proc')/str(pid)/'stat'
        assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=t
        ident.add((pid,t))
    def check(d):
        for k,h in d.items():
            g.check()
            f=x.ROOT/k
            assert f.is_file() and x.sha(f)==h,k
            files.add(f)
    def add(p):
        assert p.is_file() and not p.is_symlink(),p
        files.add(p)
    cores=list(range(8,16))+list(range(24,32))
    for c in cores:
        sib=Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text().strip()
        assert sib==f'{c%16},{c%16+16}'
    size={};ns=0
    for idx,s in enumerate(roots):
        g.check()
        items=[p for p in s.rglob('*') if p.is_file()]
        for p in items:add(p)
        size[s.name]=sum(p.stat().st_size for p in items)
        reg=x.read(s/'REGISTRATION.json');check(reg.get('inputs',reg.get('sources',{})))
        retired(reg.get('registered',reg))
        if idx in (1,3,5,6):
            cold=x.read(s/'cold/RESULT.json');auth=x.read(s/'cold/AUTH.json')
            check(auth['pins']);retired(auth)
            assert cold['status']=='PASS' and cold['actor_updates']==0 and cold['source_sha']==x.sha(s/'cold/AUTH.json')
            assert cold['reward_checks']==cold['steps']==x.read(s/'physical/END.json')['steps']<=reg['budget']['steps']
            assert cold['episodes']==reg['budget']['episodes'] and size[s.name]+2**20<reg['budget']['MiB']*2**20
            assert len(list((s/'physical').glob('slot*/*-B*/DONE.json')))==cold['episodes']
            phys+=cold['steps'];episodes+=cold['episodes']
            assert reg['units']==x.sha(s/'FIELD_UNIT_MAP.json') and reg['zero']==x.sha(s/'zero/RESULT.json')==x.sha(s/'verify/RESULT.json')
            for z in ('zero','verify'):retired(x.read(s/z/'RESOURCE.json')['parent'])
            for z in ['physical','cold/fresh']:
                folder=s/z
                r=x.read(folder/'SAMPLING.json')
                assert r['cpus']==cores and r['pauses']==r['resumes'] and r['ledger_sha256']==x.sha(folder/'ISOLATION.jsonl')
                resources[s.name+'/'+z]=r
                start=list(folder.rglob('START.json'));assert len(start)==17
                ns+=len(start)
                for f in start:
                    m=x.read(f);retired(m)
                    assert m['auth']==x.sha(s/('REGISTRATION.json' if z=='physical' else 'cold/AUTH.json'))
                    expected=14 if f.parent==folder else cores[int(f.parent.name[4:])]
                    assert m['cpu']==[expected]
        else:assert size[s.name]<[64,0,64,0,32,0,0][idx]*2**20
        for f in [*s.glob('*.json'),*(s/'analysis').glob('*.json')]:
            m=x.read(f)
            if isinstance(m,dict) and 'pid' in m and 'ticks' in m:retired(m)
            if f.name in ('PLAN.json','TIMING_PLAN.json'):check(m['inputs'])
        if idx>=2:
            path=s/'analysis' if idx in (3,5,6) else s
            m=x.read(path/'INDEPENDENT.json')
            assert m['status']=='PASS_RECOMPUTATION'
            for k,h in m.get('inputs',{}).items():
                p=path/k if '/' not in k else x.ROOT/k
                assert x.sha(p)==h
    assert ns==136 and episodes==864 and phys==1349709,(phys,episodes)
    for j in range(1104,1111):
        for base,pat in [(x.HERE,f't{j}_*'),(x.DOC,f'T{j}_*')]:
            for p in base.glob(pat):add(p)
    report=x.DOC/'T1110_REPORT.md'
    targets=re.findall(r'\]\(([^)]+)\)',report.read_text())
    for d in targets:
        target=(x.DOC/d).resolve()
        assert target.is_relative_to(x.ROOT) and (target in (receipt,manifest) or target.exists()),d
    assert receipt in [(x.DOC/d).resolve() for d in targets]
    assert sum(size.values())+4*2**20<2**30
    running=set(smi('compute-apps=pid').split()) & {str(p) for p,t in ident}
    assert not running
    lines=[]
    for f in sorted(files):
        g.check()
        lines.append(x.sha(f)+'  '+str(f.relative_to(x.ROOT))+'\n')
    assert len(lines)==len(files)
    with manifest.open('x') as f:f.writelines(lines)
    readback=manifest.read_text().splitlines()
    for l in readback:
        g.check()
        digest,k=l.split('  ',1)
        assert digest==hashlib.sha256((x.ROOT/k).read_bytes()).hexdigest()
    assert len(readback)==len(files)
    r=dict(status='PASS_LOCAL_READBACK',files=len(files),sha256_list=x.sha(manifest),bytes_by_root_before_manifest=size,
       registered_start_records=ns,retired_distinct_identities=len(ident),physical_steps=phys,episodes=episodes,resources=resources,
       local_links=len(targets),actor_updates=0,actor_optimizer_steps=0,remote='NOT_VERIFIED',closed_loop_benefit='NOT_MEASURED',decision='NO-GO',
       gpu_still_running=sorted(running),seal_guard=g.stats())
    x.write(receipt,r)
    assert x.read(receipt)==r and x.sha(manifest)==r['sha256_list']
    print(len(files),len(ident),sum(size.values()),x.sha(receipt))
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main(x.Guard())
        except Exception:
            x.write(O/f'SEAL_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()));raise
