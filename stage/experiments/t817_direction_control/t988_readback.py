"""No simulation. Cross-check per-frame clearances and paired opportunities after exit."""
import os,time,subprocess,json,math,fcntl
from pathlib import Path
import numpy as np
import t988_recovery as s
from t988_recovery import OUT,AUTH,plan,fixed,base,guard,t,read,write
from t969_analysis import query_gpu,UUID
D=base.DOC;R=fixed.RUNS;E=Path(__file__).resolve().parent
EXPECTED='84adcd2eb41beaef1638fd118ac71ecbb1395d06940374c0c08385214de61e25'
REPORT=R/'t988_report'

class IdleGPU:
    def __init__(self):
        self.meta=query_gpu();self.last=0.
        if self.meta['enabled']:
            import torch
            torch.set_num_threads(1)
            torch.cuda.set_per_process_memory_fraction(.3,0)
            self.meta.update(device=torch.cuda.get_device_name(),samples=0)
            self.check()
    def check(self):
        guard()
        if self.meta['enabled'] and time.monotonic()-self.last>=.75:
            pids=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10)
            assert set(map(int,pids.split()))<={os.getpid()},'GPU acquired by another process'
            self.meta['samples']+=1
            self.last=time.monotonic()

def prior():
    assert fixed.sha(AUTH)==EXPECTED and fixed.base.service.startticks(1020318)!='38448852'
    s.leases.verify_inputs(read(AUTH));t.check_receipt(OUT/'LOCAL_READBACK.json')
    assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
    assert fixed.base.service.startticks(1019976)!='38441299' and fixed.base.service.startticks(1020029)!='38442142'
    assert read(s.OLD/'zero/FAILED.json')['recorded_steps']==0 and not list(s.OLD.rglob('DONE.json'))
    procs={}
    for f in sorted(OUT.rglob('START.json')):
        r=read(f)
        assert r['auth']==EXPECTED and fixed.base.service.startticks(r['pid'])!=r['ticks']
        procs[str(f.parent.relative_to(OUT))]=[r['pid'],r['ticks'],r['cpu']]
    assert len(procs)==40
    a=s.end('audit');score=s.end('score')
    assert a['state']=='AUDIT_PASS' and not a['actor_updates'] and not a['missing']
    assert a['score_sha']==fixed.sha(OUT/'score/RESULT.json') and score['analysis']==a['analysis']
    for role in ('center','measure'):
        f=OUT/role/'ISOLATION.jsonl'
        events=[json.loads(x) for x in f.read_text().splitlines()]
        assert fixed.sha(f)==a['resources'][role]['ledger_sha256']
        assert events[-1]['event']=='complete'
        for ev in ('spawn','exit'):
            rows=[r for r in events if r['event']==ev]
            assert sorted(r['slot'] for r in rows)==list(range(16))
            for r in rows:
                assert procs[role+'/slot'+str(r['slot'])]==[r['pid'],r['ticks'],r['cpu']]
                assert r['cpu']==s.smt.CPUS[r['slot']] and not r.get('code',0)
    return a,score,procs

def verify():
    a,score,procs=prior()
    gpu=IdleGPU()
    if gpu.meta['enabled']:import torch
    frames=0
    origins={}
    for r in score['rows']:
        gpu.check()
        ep=fixed.ROOT/r['source']
        assert ep.is_relative_to(OUT)
        z,b,g=plan.load(ep)
        assert np.array_equal(b[:,:2],g[1:,:2])
        gap=g[:,20:23].min(0).copy()
        if gpu.meta['enabled']:
            y=torch.as_tensor(g[:,20:23].copy(),device='cuda')
            assert np.array_equal(y.amin(0).cpu().numpy(),gap)
            assert np.array_equal(y.amin(1).cpu().numpy(),g[:,20:23].min(1))
        frames+=len(g)
        if r['contact'] is not None:gap[r['contact']]=0
        flag=np.linalg.norm(b[:,:2]-z['goal'],axis=1)<=.20
        assert not flag[:-1].any() and len(b)==r['steps'] and len(z['states'])==r['decisions']
        outcome=next(label for label,test in [('collision',bool(b[-1,3])),('boundary',max(abs(b[-1,:2]))>7.5),
            ('arrival',flag[-1]),('timeout',len(b)==8400)] if test)
        assert outcome==r['outcome'] and bool(r['clear'])==(outcome=='arrival' and min(gap)>=.05)
        assert gap.tolist()==r['gap']
        assert r['stopped']==bool(outcome=='collision' and len(b)>500 and math.dist(b[-501,:2],b[-1,:2])<.025)
        if r['arm']=='center':
            origins[r['key']]=ep
        else:
            k=r['k'];assert k<len(z['actions'])
            with np.load(origins[r['key']]/'trace.npz',allow_pickle=False) as h:
                assert all(np.array_equal(z[n][:k+1],h[n][:k+1]) for n in ['states','ids','poses'])
                assert np.array_equal(z['actions'][:k],h['actions'][:k])
                ref=h['actions'][k]
            col=('drive','steer').index(r['axis'])
            assert ref.tolist()==r['reference']
            assert z['actions'][k,1-col]==ref[1-col]
            mu=np.array(r['mu'])
            mu[col]+=(-1 if r['arm'].endswith('a') else 1)*(.4 if col==0 else .31)
            assert np.array_equal(np.tanh(mu).astype('f4'),z['actions'][k])
            fut=0. if outcome=='collision' else float(g[k*100:,20:23].min())
            assert r['future_min']==fut and r['cost']==min(1.,max(0.,1.-fut/.1))
            assert float(g[:k*100+1,20:23].min())==r['prefix_min']
    assert frames==a['physics']+a['totals']['n']
    assert len(origins)==96
    groups=a['analysis']['table']; support=plan.check.independent(groups)
    assert all(v==a['analysis']['support'][k] for k,v in support.items())
    targets={}
    for axis in plan.AXES:
        for side in ('front','rear','all'):
            which=[v for v in groups if side in ('all',v['side'])]
            pairs=[v[axis] for v in which if v[axis]]
            signed=[];absolute=[];ambiguous=[];rescued=[];lost=[];changed=[];winner=[];first_both=0
            for v in which:
                pair=v[axis]
                if pair is None:continue
                u,w=score['rows'][pair['first']:pair['first']+2]
                assert u['key']==w['key']==v['key'] and u['axis']==w['axis']==axis
                assert u['sign']==-1 and w['sign']==1
                signed.append((w['future_min']-u['future_min'])*1000)
                absolute.append(abs(signed[-1]))
                if abs(u['cost']-w['cost'])<.01:ambiguous.append(v['key'])
                if v['center'] and not (u['clear'] and w['clear']):lost.append(v['key'])
                if not v['center'] and (u['clear'] or w['clear']):rescued.append(v['key'])
                if u['clear']!=w['clear']:
                    changed.append(v['key'])
                    if w['clear']:winner.append(v['key'])
                for z in (u,w):
                    if max(z['gap'][:2])<.1:first_both+=1
            stat=support['arms'][axis][side]
            assert len(changed)==stat['switches'] and len(lost)==stat['harm'] and len(rescued)==stat['rescue']
            targets[axis+'_'+side]=dict(observed=len(pairs),median_signed_mm=float(np.median(signed)) if signed else None,
              median_abs_mm=float(np.median(absolute)) if absolute else None,small=ambiguous,rescue=rescued,harm=lost,
              both_bands=first_both,switch=changed,larger_safe_on_switch=winner)
    exposures={k:plan.counts([r for r in score['rows'] if r['arm']==k]) for k in ('center','drive_a','drive_b','steer_a','steer_b')}
    assert sum(q['n'] for q in exposures.values())==len(score['rows'])
    assert sum(q['steps'] for q in exposures.values())==a['physics']
    if gpu.meta['enabled']:gpu.meta.update(frames=frames,peak_bytes=torch.cuda.max_memory_allocated())
    return dict(auth=EXPECTED,receipt=fixed.sha(OUT/'LOCAL_READBACK.json'),procs=procs,frames=frames,
        gpu=gpu.meta,detail=targets,exposures=exposures,remote_readback=False)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not REPORT.exists() and not s.cal.resource()['overlap']
        info=verify()
        REPORT.mkdir()
        write(REPORT/'DETAIL.json',info)
        print(info['gpu'],info['frames'],info['exposures'])
