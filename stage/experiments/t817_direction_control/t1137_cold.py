"""Cold replay from saved ticks. No stepping or training. Runs under the Stage supervisor."""
import fcntl,os,sys,time,json,math,gzip,traceback
from pathlib import Path
import struct,hashlib,itertools
from unittest.mock import patch
import numpy as np
import t1091_r1_exporter as x
import t1091_r1_cold as c
from t1095_gate_cold_v2 import events,check_r1,redraw,step,World
import t1124_workers as w
HERE=Path(__file__).resolve()
NEW=x.RUNS/'t1137_hold'
BASE=x.RUNS/'t1102_coordination'
from t1102_packet import packet
def paths(key):
    assert key=='fresh'
    return NEW,NEW/'cold'
def expected(b,k,q):
    cast=lambda v:struct.unpack('f',struct.pack('f',v))[0]
    if k in range(1,6):return dict(a=[cast(.76),cast(.9*(2*b-3))],source='fixed')
    if k==6:return dict(a=[cast(.76),q[1]],source='hold_drive')
    return dict(a=q,source='frozen')
class Replay(World):
    def __init__(self):
        import mujoco as mj
        from t1129_independent import Assembled
        from t1096_geometry_audit import refit_world
        from t947_range import measure
        self.base=Assembled(mj)
        self.mj=mj;self.m=self.base.m;self.g=self.base.g;self.parts=self.base.parts
        self.measure=measure;self.refit=refit_world
        self.contract=x.read(x.RUNS/'t1128_factory/ASSEMBLY_CONTRACT.json')
        self.certificates=0;self.max_gap_err=0.;self.max_ray_err=0.
    def reset(self,card):
        self.base.reset(card)
        self.d=self.base.d
        self.start=np.array(card['origin']);self.velocity=np.array(card['velocity'])
        assert self.base.fields(self.contract)==self.contract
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
    new_steps=new_episodes=prefixes=0
    pe=ce=te=ae=re=0.
    rows=frames=steps=episodes=mismatch=hit=nterms=sat=0
    names=sorted(k[:-2] for k in reg['cards'] if k.endswith('_O'))
    assert len(names)==32 and len(reg['cards'])==64
    for name in [base+suffix for base in names[i::16] for suffix in ['_M','_O']]:
        card=reg['cards'][name];lim=zero[name]['limits']
        frozen=x.read(x.RUNS/'t1136_handoff/FROZEN.json')['rows']
        for b in (1,2):
            world.reset(card)
            ep=root/f'{name}-B{b}'
            witness=x.read(ep/'ASSEMBLY.json')
            assert witness['model']=='349c988bbdf19a6557be9c86070d8515a088f98b3a14dcb20de5e36730f6f3b8'
            assert witness['initial']==zero[name]['initial'] and witness['scene']==zero[name]['scene']
            assert witness['config']==c.hash_obj(world.contract) and witness['name']==name
            ds=list(map(json.loads,(ep/'decisions.jsonl').read_text().splitlines()))
            with gzip.open(ep/'ticks.jsonl.gz','rb') as stream:raw=list(stream)
            tt=list(map(json.loads,raw))
            done=x.read(ep/'DONE.json')
            assert (done['actor_sha'],done['name'],done['b'])==(reg['actor_sha'],name,b)
            assert 600<len(tt)==done['steps']<=1800 and len(ds)==math.ceil(len(tt)/100)
            assert done['status']==tt[-1]['status'] and len(done['rows'])==len(ds)-1
            assert c.hash_obj(ds[0]['frame'])==zero[name]['initial'] and ds[0]['query']==zero[name]['action']
            new_steps+=len(tt);new_episodes+=1
            target=frozen[name+':'+('L' if b==1 else 'R')]
            loc=x.ROOT/target['path']
            with loc.open('rb') as stream:base_ds=list(map(json.loads,itertools.islice(stream,7)))
            with gzip.open(loc.with_name('ticks.jsonl.gz'),'rb') as stream:old=list(itertools.islice(stream,601))
            assert raw[:600]==old[:600] and hashlib.sha256(b''.join(old[:600])).hexdigest()==target['prefix'][4]
            assert ds[:6]==base_ds[:6] and all(ds[6][k]==base_ds[6][k] for k in ('frame','query','observation_hash'))
            assert ds[6]['query']==base_ds[6]['command']['a']==target['original']
            assert ds[6]['command']['a']==target['candidate'] and target['candidate'][0]!=target['original'][0]
            before=json.loads(old[600])
            assert before['ctrl'][:2]==tt[600]['ctrl'][:2] and all(tt[600]['ctrl'][j]>before['ctrl'][j] for j in (2,3))
            prefixes+=1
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
    assert (root/'steps.u8').read_bytes()==b'1'*new_steps and new_episodes==8 and episodes==8
    return dict(steps=steps,new_steps=new_steps,new_episodes=new_episodes,prefixes=prefixes,episodes=episodes,frames=frames,rows=rows,clipped=sat,packet_error=pe,control_error=ce,
           time_error=te,gap_error=world.max_gap_err,ray_error=world.max_ray_err,actor_round_error=ae,
           interval_checks=world.certificates,post_only_disagreements=mismatch,contact_ticks=hit,rtg_error=re,reward_checks=nterms)
def pins(src):
    files=[HERE,x.HERE/'t1095_gate_cold_v2.py',x.HERE/'t1091_r1_export_audit.py',x.HERE/'t946_geometry.py',
           src/'REGISTRATION.json',src/'physical/END.json',src/'FIELD_UNIT_MAP.json',src/'zero/RESULT.json',
           src/'verify/RESULT.json',x.DOC/'T1137_HOLD_PROTOCOL.md',x.HERE/'t1102_packet.py',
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
    assert stats['episodes']==128 and stats['new_episodes']==128 and stats['new_steps']==x.read(src/'physical/END.json')['steps']
    assert stats['prefixes']==128 and stats['steps']<=230400 and stats['reward_checks']==stats['steps']
    for k,v in reg['sources'].items():assert x.sha(x.ROOT/k)==v,k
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
        with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:master(sys.argv[1])
            except BaseException:
                x.write(NEW/'COLD_FAILURE.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
                raise
