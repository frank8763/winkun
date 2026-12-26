"""Recompute from physical evidence without the exporter, labeler, hull or policy implementation."""
import math,itertools,gzip,json
from pathlib import Path
import numpy as np
import t1091_r1_cold as c
from t1091_r1_export_audit import World
from t1093_gru import step
O=Path(__file__).resolve().parents[2]/'runs/t817_direction_control/t1093_local'
def read(f):return json.loads(f.read_text())
def ref(q,a):
    edges=[]
    for i,j in itertools.permutations(range(len(a)),2):
        u=np.array(a[i])
        v=np.array(a[j])-u
        n=np.array([-v[1],v[0]])/np.linalg.norm(v)
        gaps=(np.array(a)-u)@n
        if min(gaps)>-1e-12 and max(gaps)>1e-12:edges.append(float((q-u)@n))
    return min(edges,default=None),min((float(np.linalg.norm(q-b)) for b in a),default=None)
def check_support(a,case,rows):
    q=np.array(a[0])
    assert case['query']==a[0]
    for name,arm in [('wide',[1,2,3,4]),('local',[5,6,7,8])]:
        for mode in ('all','complete','known'):
            cloud=[a[b] for b in arm if mode=='all' or (rows[b]['full'] if mode=='complete' else rows[b]['y']!=None)]
            m,d=ref(q,cloud)
            g=case[name][mode]
            assert g['n']==len(cloud) and g['inside']==(m!=None and m>1e-9)
            for y,z in [(m,g['margin']),(d,g['distance'])]:assert y==z or abs(y-z)<1e-12

def redraw(card,b,f,cmd):
    key=[10931218,card['family'],b]
    s=1-2*card['mirror']
    lo,hi=[.08,-.96],[.76,.96]
    if b>=5:
        x,y=f['previous']
        a=1 if b in (7,8) else -1
        d=s*(1 if b in (6,8) else -1)
        lo=[max(-1,x+min(0,a*.16)),max(-1,y+min(0,d*.12))]
        hi=[min(1,x+max(0,a*.16)),min(1,y+max(0,d*.12))]
    v=np.random.Generator(np.random.PCG64(key)).uniform(size=2)
    if s<0:v[1]=1.-v[1]
    assert cmd['key']==key and cmd['low']==lo and cmd['high']==hi and cmd['source']==('wide' if b<=4 else 'local')
    c.same(cmd['a'],(lo+np.subtract(hi,lo)*v).astype('f4'),0)
    assert abs(cmd['density_before_float32']*math.prod(np.subtract(hi,lo))-1)<1e-12

def events(ticks,k):
    t=100*k
    z=ticks[-1]
    dt=len(ticks)-t
    cause=None
    if z['flags'][0]:
        f,r=['real_circle_obs_'+str(i) in z['contact'] for i in range(2)]
        cause='both' if f and r else 'rear' if r else 'front' if f else 'other'
    g=np.array([v['gap'] for v in ticks])
    past=(g[:t]<.05).any(0).tolist()
    out=[]
    for j in (1,2,3):
        h=100*j
        n=min(dt,h)
        hit=cause if dt<=h else None
        value=1 if hit else 0 if dt>=h else None
        near=[]
        for col in g[t:t+n].T:
            v=np.flatnonzero(col<.05)
            near.append(int(v[0]+1) if len(v) else None)
        out.append(dict(n=n,h=h,full=dt>=h,y=value,cause=hit,hit_step=dt if hit else None,
                        hazard=value if dt>h-100 else None,first_below_steps=near,prior_below=past,
                        censored=None if value!=None else z['status'],
                        warning=k==5 and hit=='rear' and 100<=dt<=300 and past==[False,False]))
    return out

def check_r1(ticks,k,r,a):
    fut=ticks[100*k:100*k+300]
    st=fut[-1]['status']
    if st=='running':st='window_complete'
    assert r['terminal_status']==st and r['observed_steps']==len(fut) and r['observed_until_s']==fut[-1]['time']
    assert r['y_collision']==a['y'] and r['censoring_reason']==(a['censored'] or 'none')
    assert r['window_complete']==r['eligible_brier']==r['eligible_regression']==a['full']
    assert r['clearance_scope']==('complete_window' if a['full'] else 'observed_prefix_only')
    assert all(r[t]==(st==t) for t in ('collision','timeout','arrival','offroad','missing'))
    assert abs(r['observed_horizon_s']-len(fut)*.002)<1e-10
    near=[i for i in a['first_below_steps']+[a['hit_step']] if i is not None]
    assert abs(r['event_time_s']-min(near)/500)<1e-10 if near else r['event_time_s'] is None
    gap=np.min([z['gap'] for z in fut],axis=0)
    c.same(gap,[r['front_clearance_m'],r['rear_clearance_m']])
    c.same(gap*1000,[r['c_f_mm'],r['c_r_mm']])

def audit(slot,work,guard):
    reg=read(O/'REGISTRATION.json')
    zero=read(O/'zero/RESULT.json')['cards']
    support=read(O/'SUPPORT.json')['cases']
    weights={k:np.array(v) for k,v in read(O.parent/'t979_policy/fit/RESULT.json')['models']['ordinary_remaining']['state'].items()}
    bounds=c.check_units(read(O/'FIELD_UNIT_MAP.json'))
    w=World()
    root=O/'physical'/f'slot{slot}'
    num,frames,steps,sat,rows=0,0,0,0,0
    pe=ce=te=ae=0.
    for name in sorted(reg['cards'])[2*slot:2*slot+2]:
        card=reg['cards'][name]
        w.reset(card)
        lim=zero[name]['limits']
        acts=[]
        target=[]
        for b in range(9):
            guard.check(True)
            ep=root/f'{name}-B{b}'
            dec=list(map(json.loads,(ep/'decisions.jsonl').read_text().splitlines()))
            with gzip.open(ep/'ticks.jsonl.gz','rt') as stream:ticks=list(map(json.loads,stream))
            done=read(ep/'DONE.json')
            assert (done['actor_sha'],done['name'],done['b'])==(reg['actor_sha'],name,b)
            assert len(ticks)==done['steps'] and 500<len(ticks)<=900
            assert done['status']==ticks[-1]['status'] and len(dec)==math.ceil(len(ticks)/100)
            assert c.hash_obj(dec[0]['frame'])==zero[name]['initial']
            assert c.hash_obj([z['frame'] for z in dec[:6]])==support[name]['prefix']
            if b==0:prefix=c.hash_obj(ticks[:500])
            else:assert c.hash_obj(ticks[:500])==prefix
            h=np.zeros(24)
            assert len(done['rows'])==len(dec)-5
            for k,d in enumerate(dec):
                f=d['frame']
                assert d['k']==k and f['step']==k*100
                if k:
                    prev=ticks[100*k-1]
                    assert f['time']==prev['time'] and f['qpos']==prev['qpos']
                    assert f['previous']==dec[k-1]['command']['a'] and f['previous_count']==100
                assert np.all(np.array(f['packet'])>=bounds[0]) and np.all(np.array(f['packet'])<=bounds[1])
                pe=max(pe,c.packet(f))
                w.check_frame(f)
                h,act=step(weights,h,np.array(f['packet']))
                c.same(act.astype('f4'),d['query'],0)
                ae=max(ae,float(np.max(abs(act-d['query']))))
                if k==5 and b:redraw(card,b,f,d['command'])
                else:assert d['command']==dict(a=d['query'],source='frozen')
                if k>=5:
                    assert d['observation_hash']==c.hash_obj([v['frame']['packet'] for v in dec[k-5:k+1]])
                    assert d['action_hash']==c.hash_obj(d['command']['a'])
                    r=done['rows'][k-5]
                    assert r['time']==f['time'] and r['step']==k*100 and r['k']==k
                    a=events(ticks,k)
                    assert a==r['horizons']
                    check_r1(ticks,k,r['r1'],a[-1])
                    rows+=1
                    if k==5:
                        acts.append(d['command']['a'])
                        target.append(a[-1])
            for i,z in enumerate(ticks,1):
                guard.check()
                assert z['step']==i and abs(z['time']-i*.002)<1e-10
                te=max(te,abs(z['time']-i*.002))
                assert z['entered']==dec[(i-1)//100]['command']['a']
                pair,_,v,clipped=c.action(z['entered'],lim)
                c.same(z['center'],pair)
                c.same(z['ctrl'],v)
                ce=max(ce,max(abs(a-b) for a,b in zip(v,z['ctrl'])))
                sat+=int(any(clipped))
                coll,arr,to,off=z['flags']
                assert coll==bool(z['contact']) and off==(max(map(abs,z['qpos'][:2]))>7.5)
                assert to==(i==900 and not coll and not arr)
                assert z['status']==('collision' if coll else 'offroad' if off else 'arrival' if arr else 'timeout' if to else 'running')
                assert (i==len(ticks))==(z['status']!='running')
                w.check_tick(z)
            num+=1
            frames+=len(dec)
            steps+=len(ticks)
        check_support(acts,support[name],target)
    assert (root/'steps.u8').read_bytes()==b'1'*steps
    return dict(steps=steps,episodes=num,frames=frames,rows=rows,clipped=sat,packet_error=pe,control_error=ce,
                time_error=te,gap_error=w.max_gap_err,ray_error=w.max_ray_err,actor_round_error=ae,interval_checks=w.certificates)
