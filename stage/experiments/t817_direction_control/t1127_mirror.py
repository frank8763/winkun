"""One preregistered mirrored command pair. No policy calls or stepping."""
from pathlib import Path
import fcntl,sys,traceback,math,subprocess
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1127_mirror'
T=x.RUNS/'t1098_readout'
S=x.RUNS/'t1126_prefix'
F=x.RUNS/'t1109_fork'
P=x.DOC/'T1127_MIRROR_PROTOCOL.md'
SUP=T/'preflight/support_contract.json'
REG=O/'REGISTRATION.json'
def rel(p):return str(p.relative_to(x.ROOT))
def index(p):
    assert x.sha(p/'SHA256.txt')==x.read(p/'LOCAL_READBACK.json')['sha256_list']
    return {k:h for h,k in (row.split('  ',1) for row in (p/'SHA256.txt').read_text().splitlines())}
def register(g):
    assert x.sha(P)=='f686d0e240060f9e3ee37105959b293fcda84ca1bae7e53f6eb165dad731b4df'
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    assert x.sha(SUP)=='290d3bea631135930b8a6d017b57efe7efb6ba50b9e168e18bee4a5ba5495d49'
    files=[P,x.EX/'retention_memory/resource_isolation.py']
    for p in (S,T):files.extend([p/'SHA256.txt',p/'LOCAL_READBACK.json'])
    for p,items in [(T,[SUP,T/'preflight/manifest.jsonl',T/'preflight/INDEPENDENT.json',T/'preflight/manifest_counts.json']),
                    (S,[SUP,F/'REGISTRATION.json',F/'zero/RESULT.json',F/'verify/RESULT.json',F/'FIELD_UNIT_MAP.json',F/'split_manifest.json',S/'REGISTRATION.json',S/'INDEPENDENT.json',S/'ATTR_INDEPENDENT.json',x.DOC/'T1126_PREFIX_REPORT.md',x.DOC/'T1126_PREFIX_PROTOCOL.md'])]:
        known=index(p)
        for f in items:
            assert x.sha(f)==known[rel(f)],f
            files.append(f)
    assert x.read(T/'preflight/INDEPENDENT.json')['status']=='PASS'
    assert x.read(S/'ATTR_INDEPENDENT.json')['status']=='PASS_EDGE_RECOMPUTATION'
    assert x.read(S/'INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
    prev=x.read(S/'LOCAL_READBACK.json')
    retired=prev['retired']+[[prev['pid'],prev['ticks']]]
    for pid,t in retired:
        f=Path('/proc',str(pid),'stat')
        assert not f.exists() or int(f.read_text().rsplit(')',1)[1].split()[19])!=t
    for k in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{k}/topology/thread_siblings_list').read_text().strip()==f'{k%16},{k%16+16}'
    files.extend(x.HERE/n for n in ['t1091_r1_exporter.py','t1098_data.py','t1098_fit.py','t1093_gpu.py','t1127_mirror.py','t1127_independent.py'])
    assert not list(O.glob('*'))
    x.write(REG,dict(pins={rel(f):x.sha(f) for f in files},arms=[[.76,-.90],[.76,.90]],radius=.0618029965255788,
            actions=677,rows=4437,prior_retired=retired,split='TRAIN only, all 8 T1109 families, seen',
            phase2='only after support AND independent pass, separate static input seal before use',
            actor=x.read(F/'REGISTRATION.json')['actor_sha'],cap=dict(physics=0,static_per_route=32,wall_per_stage=210,bytes=16*2**20),
            resources=g.stats(),**x.identity(),**x.BASE))
def main(g):
    r=x.read(REG)
    for k,h in r['pins'].items():assert x.sha(x.ROOT/k)==h
    c=x.read(SUP)
    assert r['radius']==c['d_max'] and c['train_unique']==r['actions']==len(c['train_actions'])
    from t1098_fit import Device
    dev=Device(g)
    t=dev.t
    pts=dev.tensor(c['train_actions'])
    a=dev.tensor(np.array(r['arms'],dtype='f4').astype(float))
    def pair(v):
        dev.check()
        return t.cdist(v,pts,compute_mode='donot_use_mm_for_euclid_dist')
    with t.inference_mode():
        loo=pair(pts)
        loo.fill_diagonal_(float('inf'))
        rank=math.ceil(len(pts)*.95)
        radius=float(loo.amin(1).sort().values[rank-1])
        assert abs(radius-r['radius'])<1e-12 and rank==c['rank']
        dist=pair(a)
        reflected=pair(pts*dev.tensor([1.,-1.])).amin(1)
        background={}
        for name,mask in [('negative',pts[:,1]<0),('zero',pts[:,1]==0),('positive',pts[:,1]>0)]:
            background[name]=[int((reflected[mask]<=c['d_max']).sum()),int(mask.sum())]
        arms=[]
        for j,d in enumerate(dist):
            nearest=int(d.argmin())
            ids=t.where(d<=c['d_max'])[0].tolist()
            arms.append(dict(action=a[j].tolist(),nearest_index=nearest,nearest=pts[nearest].tolist(),distance=float(d[nearest]),
              headroom=c['d_max']-float(d[nearest]),inside_ids=ids,count=len(ids),passed=bool(ids)))
        record=dict(arms=arms,rank=rank,loo_radius=radius,threshold=c['d_max'],all_supported=all(z['passed'] for z in arms),
            reflected_by_original_sign=background,reg_sha=x.sha(REG),physics=0,resources=dev.summary(),**x.identity(),**x.BASE)
        x.write(O/'RESULT.json',record)
        print(record)
if __name__=='__main__':
    with x.locked(), (x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard()
        mode=sys.argv[1]
        assert mode in ['register','support']
        if mode=='register':O.mkdir()
        else:
            assert REG.exists() and not (O/'RESULT.json').exists()
            x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity()))
        try:
            if mode=='register':register(g)
            else:
                with (x.RUNS.parent/'.stage_gpu.lock').open('rb') as a, (x.RUNS/'.stage_gpu.lock').open('rb') as b:
                    for f in (a,b):fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    main(g)
        except BaseException:
            x.write(O/('FAILED_'+mode+'.json'),dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
