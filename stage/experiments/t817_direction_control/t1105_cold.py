"""Cold replay from saved ticks. No stepping or training. Runs under the Stage supervisor."""
import os,sys,time,json,math,gzip,traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
import t1091_r1_exporter as x
import t1091_r1_cold as c
from t1095_gate_cold_v2 import events,check_r1,redraw,step,World
import t988_workers as w
HERE=Path(__file__).resolve()
NEW=x.RUNS/'t1105_release'
BASE=x.RUNS/'t1102_coordination'
from t1102_packet import packet
def paths(key):
    assert key=='fresh'
    return NEW,NEW/'cold'
def expected(b,k,q):
    active=[(),(4,5),(4,5),(4,5,6),(4,5,6),tuple(range(1,7)),tuple(range(1,7)),tuple(range(1,7)),tuple(range(1,7))]
    if k in active[b]:u=(.76,(-1)**(b+1)*.9)
    elif k in ((8,9,10) if b in [1,2,3,4] else (7,8,9,10,11) if b in [7,8] else ()):u=(-1,0)
    else:return dict(a=q,source='frozen')
    return dict(a=list(map(float,map(np.float32,u))),source='fixed')
class Replay(World):
    def position(self,qpos,step,refit):
        self.m.geom_pos[self.g,:2]=self.start+(step*.002)*self.velocity
        if refit:self.refit(self.m,self.g)
        self.d.qpos[:]=qpos
        self.mj.mj_forward(self.m,self.d)
        assert self.d.time==0
    def contacts(self):
        pairs={(int(z.geom1),int(z.geom2)) for z in self.d.contact}
        return sorted(self.m.geom(g).name for g in self.g if any((g,i) in pairs or (i,g) in pairs for i in self.parts))
    def check(self,prev,t):
        self.position(prev,t['step'],True)
        pre=self.contacts()
        assert pre==t['contact'],(t['step'],pre,t['contact'])
        super().check_tick(dict(t,contact=[],gap=t['surface'][:2]))
        for j,g in enumerate(self.g[:2]):
            assert t['gap'][j]==(0. if self.m.geom(g).name in pre else t['surface'][j])
        return int(self.contacts()!=pre)
def audit(src,i):
    reg=x.read(src/'REGISTRATION.json')
    zero=x.read(src/'zero/RESULT.json')['cards']
    weights={k:np.array(v) for k,v in x.read(x.RUNS/'t979_policy/fit/RESULT.json')['models']['ordinary_remaining']['state'].items()}
    bounds=c.check_units(x.read(src/'FIELD_UNIT_MAP.json'))
    world=Replay()
    root=src/'physical'/f'slot{i}'
    pe=ce=te=ae=re=0.
    rows=frames=steps=episodes=mismatch=hit=nterms=sat=0
    for name in sorted(reg['cards'])[i::16]:
        card=reg['cards'][name]
        world.reset(card)
        lim=zero[name]['limits']
        oldpins=x.read(BASE/'cold/AUTH.json')['pins']
        assert card==x.read(BASE/'REGISTRATION.json')['cards'][name]
        for b in range(1,9):
            ep=root/f'{name}-B{b}'
            ds=list(map(json.loads,(ep/'decisions.jsonl').read_text().splitlines()))
            with gzip.open(ep/'ticks.jsonl.gz','rt') as stream:tt=list(map(json.loads,stream))
            done=x.read(ep/'DONE.json')
            assert (done['actor_sha'],done['name'],done['b'])==(reg['actor_sha'],name,b)
            assert 500<len(tt)==done['steps']<=1800 and len(ds)==math.ceil(len(tt)/100)
            assert done['status']==tt[-1]['status'] and len(done['rows'])==len(ds)-1
            assert c.hash_obj(ds[0]['frame'])==zero[name]['initial']
            if b<=4:
                ref=BASE/'physical'/f'slot{i}'/f'{name}-B{[0,3,4,7,8][b]}'
                stop=800
            elif b<=6:
                ref=BASE/'physical'/f'slot{i}'/f'{name}-B0'
                stop=100
            else:
                ref=root/f'{name}-B{b-2}'
                stop=700
            if b<=6:
                for fn in ('ticks.jsonl.gz','decisions.jsonl'):
                    assert x.sha(ref/fn)==oldpins[str((ref/fn).relative_to(x.ROOT))]
            with gzip.open(ref/'ticks.jsonl.gz','rt') as stream:base_t=list(map(json.loads,stream))
            base_ds=list(map(json.loads,(ref/'decisions.jsonl').read_text().splitlines()))
            assert tt[:stop]==base_t[:stop]
            for prior,d in zip(base_ds[:stop//100],ds[:stop//100],strict=True):
                assert all(prior[k]==d[k] for k in ['frame','query','command','k'])
            if len(tt)>stop:assert ds[stop//100]['frame']==base_ds[stop//100]['frame']
            hidden=np.zeros(24)
            for k,d in enumerate(ds):
                f=d['frame']
                assert d['k']==k and f['step']==k*100
                if k:
                    prev=tt[100*k-1]
                    assert f['time']==prev['time'] and f['qpos']==prev['qpos']
                    assert f['previous']==ds[k-1]['command']['a'] and f['previous_count']==100
                a=np.array(f['packet'])
                assert (a>=bounds[0]).all() and (a<=bounds[1]).all()
                pe=max(pe,packet(f))
                world.check_frame(f)
                hidden,u=step(weights,hidden,a)
                c.same(u.astype('f4'),d['query'],0)
                ae=max(ae,float(np.max(abs(u-d['query']))))
                assert d['command']==expected(b,k,d['query'])
                if k>=1:
                    assert d['observation_hash']==c.hash_obj([v['frame']['packet'] for v in ds[max(0,k-5):k+1]])
                    assert d['action_hash']==c.hash_obj(d['command']['a'])
                    r=done['rows'][k-1]
                    assert r['time']==f['time'] and r['step']==k*100 and r['k']==k
                    win=events(tt,k)
                    assert win==r['horizons']
                    check_r1(tt,k,r['r1'],win[-1])
                    if src==NEW:
                        rt=math.fsum(z['reward'] for z in tt[k*100:])
                        assert abs(rt-r['rtg'])<1e-9 and math.isfinite(rt)
                        re=max(re,abs(rt-r['rtg']))
                    rows+=1
            prev=ds[0]['frame']['qpos']
            for j,z in enumerate(tt,1):
                assert z['step']==j and abs(z['time']-j*.002)<1e-10
                te=max(te,abs(z['time']-j*.002))
                assert z['entered']==ds[(j-1)//100]['command']['a']
                pair,_,v,clipped=c.action(z['entered'],lim)
                c.same(z['center'],pair)
                c.same(z['ctrl'],v)
                ce=max(ce,max(abs(a-b) for a,b in zip(v,z['ctrl'])))
                sat+=int(any(clipped))
                coll,arr,to,off=z['flags']
                assert coll==bool(z['contact']) and off==(max(map(abs,z['qpos'][:2]))>7.5)
                assert to==(j==1800 and not coll and not arr)
                assert z['status']==('collision' if coll else 'offroad' if off else 'arrival' if arr else 'timeout' if to else 'running')
                assert (j==len(tt))==(z['status']!='running')
                hit+=int(coll)
                mismatch+=world.check(prev,z)
                prev=z['qpos']
                if src==NEW:
                    assert len(z['terms'])==10 and abs(math.fsum(z['terms'])-z['reward'])<1e-10
                    nterms+=1
            episodes+=1
            frames+=len(ds)
            steps+=len(tt)
    assert (root/'steps.u8').read_bytes()==b'1'*steps
    return dict(steps=steps,episodes=episodes,frames=frames,rows=rows,clipped=sat,packet_error=pe,control_error=ce,
           time_error=te,gap_error=world.max_gap_err,ray_error=world.max_ray_err,actor_round_error=ae,
           interval_checks=world.certificates,post_only_disagreements=mismatch,contact_ticks=hit,rtg_error=re,reward_checks=nterms)
def pins(src):
    files=[HERE,x.HERE/'t1095_gate_cold_v2.py',x.HERE/'t1091_r1_export_audit.py',x.HERE/'t946_geometry.py',
           src/'REGISTRATION.json',src/'physical/END.json',src/'FIELD_UNIT_MAP.json',src/'zero/RESULT.json',
           src/'verify/RESULT.json',x.DOC/'T1105_RELEASE_PROTOCOL.md',x.HERE/'t1102_packet.py',
           *sorted((src/'physical').glob('slot*/*-B*/*.*'))]
    return {str(p.relative_to(x.ROOT)):x.sha(p) for p in files if p.is_file()}
def retired(p):
    a=x.read(p/'START.json')
    assert str(w.fixed.base.service.startticks(a['pid']))!=str(a['ticks'])
    return a
def master(key):
    src,out=paths(key)
    reg=x.read(src/'REGISTRATION.json')
    for k,v in reg['sources'].items():assert x.sha(x.ROOT/k)==v,k
    assert x.sha(src/'FIELD_UNIT_MAP.json')==reg['units'] and x.sha(src/'zero/RESULT.json')==reg['zero']
    assert x.read(src/'zero/RESULT.json')==x.read(src/'verify/RESULT.json')
    for d in [src/'physical',*sorted((src/'physical').glob('slot*'))]:
        assert retired(d)['auth']==x.sha(src/'REGISTRATION.json')
    out.mkdir()
    auth=out/'AUTH.json'
    x.write(auth,dict(pins=pins(src),actor_sha=reg['actor_sha'],physics=0,wall=1780,**x.identity()))
    w.pilot.OUT=out
    w.pilot.start=time.monotonic()
    w.pilot.AUTH=auth
    def end(folder):
        if folder in ('zero','verify'):return x.read(src/folder/'RESULT.json')
        assert retired(out/folder)['auth']==x.sha(auth)
        return x.read(out/folder/'RESULT.json')
    def guard():
        assert os.sched_getaffinity(0)=={14} and not (out/'STOP').exists()
    w.end=end
    w.guard=guard
    d=out/key
    d.mkdir()
    x.write(d/'START.json',dict(**x.identity(),auth=x.sha(auth),start=w.pilot.start))
    results=w.supervise(d,{},key,HERE)
    stats={k:(max if 'error' in k else sum)(r[k] for r in results) for k in results[0]}
    assert stats['episodes']==len(reg['cards'])*8 and stats['steps']==x.read(src/'physical/END.json')['steps']
    assert x.read(auth)['pins']==pins(src)
    x.write(out/'RESULT.json',dict(status='PASS',**stats,source_sha=x.sha(auth),physics_added=0,**x.BASE))
    print(stats,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':
        key=sys.argv[2]
        i=int(sys.argv[3])
        src,out=paths(key)
        d=out/key/f'slot{i}'
        d.mkdir()
        assert os.sched_getaffinity(0)=={w.CPUS[i]} and os.getppid()==x.read(d.parent/'START.json')['pid']
        x.write(d/'START.json',dict(**x.identity(),auth=x.sha(out/'AUTH.json')))
        import mujoco
        def forbid(*args,**kwargs): raise AssertionError('no integration')
        with patch.object(mujoco,'mj_step',forbid),patch.object(mujoco,'mj_step1',forbid),patch.object(mujoco,'mj_step2',forbid):
            x.write(d/'RESULT.json',audit(src,i))
    else:
        with x.locked():master(sys.argv[1])
