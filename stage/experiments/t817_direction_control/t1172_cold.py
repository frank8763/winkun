"""Independent tick reconstruction. Integrators disabled, no producer or fitting calls."""
import math,gzip,json
from unittest.mock import patch
import numpy as np
from t1162_control import R,load,sha
from t1096_cold import Replay,events,check_r1,step,c
def audit(src,i,guard):
    import mujoco
    def forbidden(*args,**kwargs):raise RuntimeError('integration forbidden')
    with patch.object(mujoco,'mj_step',forbidden),patch.object(mujoco,'mj_step1',forbidden),patch.object(mujoco,'mj_step2',forbidden):
        return reconstruct(src,i,guard)
def reconstruct(src,i,guard):
    reg=load(src/'REGISTRATION.json')
    old=R/'t1097_returns'
    baseline=load(old/'REGISTRATION.json')['cards']
    ref=load(R/'t1171_train_tiling/INDEPENDENT.json')['findings']
    jobs=sorted((name,int(k)) for k,z in ref['table'].items() for name in z['starts'])
    assert [list(v) for v in jobs]==reg['jobs']
    initial=load(old/'verify/RESULT.json')['cards']
    weights={k:np.array(v) for k,v in load(R/'t979_policy/fit/RESULT.json')['models']['ordinary_remaining']['state'].items()}
    bounds=c.check_units(load(old/'FIELD_UNIT_MAP.json'))
    w=Replay()
    p=src/'physical'/f'slot{i}'
    pe=ce=te=ae=re=0.
    count=frames=steps=mismatch=sat=0
    cases={}
    for name,key in jobs[i::16]:
        guard.check(True)
        card=baseline[name]
        assert card==reg['cards'][name] and card['split']=='TRAIN'
        w.reset(card)
        lim=initial[name]['limits']
        block=ref['table'][str(key)]
        b=1000+key
        ep=p/f'{name}-B{b}'
        ds=list(map(json.loads,(ep/'decisions.jsonl').read_text().splitlines()))
        with gzip.open(ep/'ticks.jsonl.gz','rt') as f:tt=list(map(json.loads,f))
        done=load(ep/'DONE.json')
        assert (done['actor_sha'],done['name'],done['b'])==(reg['actor_sha'],name,b)
        assert 500<len(tt)==done['steps']<=900 and len(ds)==math.ceil(len(tt)/100)
        assert done['status']==tt[-1]['status'] and len(done['rows'])==len(ds)-5
        assert c.hash_obj(ds[0]['frame'])==initial[name]['initial']
        assert ds[5]['observation_hash']==ref['hist'][name]
        hidden=np.zeros(24)
        rows=[]
        for k,d in enumerate(ds):
            f=d['frame']
            assert d['k']==k and f['step']==k*100
            if k:
                prev=tt[100*k-1]
                assert f['time']==prev['time'] and f['qpos']==prev['qpos']
                assert f['previous']==ds[k-1]['command']['a'] and f['previous_count']==100
            a=np.array(f['packet'])
            assert (a>=bounds[0]).all() and (a<=bounds[1]).all()
            pe=max(pe,c.packet(f))
            w.check_frame(f)
            hidden,u=step(weights,hidden,a)
            c.same(u.astype('f4'),d['query'],0)
            ae=max(ae,float(np.max(abs(u-d['query']))))
            if k==5:assert d['command']==dict(a=block['a'],source='TRAIN_VERTEX',cell=key)
            else:assert d['command']==dict(a=d['query'],source='frozen')
            if k>=5:
                assert d['observation_hash']==c.hash_obj([v['frame']['packet'] for v in ds[k-5:k+1]])
                assert d['action_hash']==c.hash_obj(d['command']['a'])
                r=done['rows'][k-5]
                assert r['time']==f['time'] and r['step']==k*100 and r['k']==k
                win=events(tt,k)
                assert win==r['horizons']
                check_r1(tt,k,r['r1'],win[-1])
                rt=math.fsum(z['reward'] for z in tt[k*100:])
                assert abs(rt-r['rtg'])<1e-9 and math.isfinite(rt)
                re=max(re,abs(rt-r['rtg']))
                values=[min(z['gap'][j] for z in tt[k*100:k*100+300])*1000 for j in range(2)]
                rows.append(dict(k=k,h=d['observation_hash'],act=d['command']['a'],win=win[-1],G=rt,mm=values))
        prev=ds[0]['frame']['qpos']
        for j,z in enumerate(tt,1):
            if j%100==0:guard.check()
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
            assert to==(j==900 and not coll and not arr)
            assert z['status']==('collision' if coll else 'offroad' if off else 'arrival' if arr else 'timeout' if to else 'running')
            assert (j==len(tt))==(z['status']!='running')
            mismatch+=w.check(prev,z)
            prev=z['qpos']
            assert len(z['terms'])==10 and abs(math.fsum(z['terms'])-z['reward'])<1e-10
        gaps=[min(t['gap'][j] for t in tt)*1000 for j in range(2)]
        terms=[math.fsum(t['terms'][j] for t in tt[500:]) for j in range(10)]
        assert abs(math.fsum(terms)-rows[0]['G'])<1e-9
        status=tt[-1]['status']
        cases[ep.name]=dict(name=name,cell=key,rows=rows,terms=terms,minimum_mm=gaps,terminal=status,end_step=len(tt),
              safe50=status in ('arrival','timeout') and min(gaps)>=50,contact=tt[-1]['contact'],
              prefix=[c.hash_obj([z['frame'] for z in ds[:6]]),c.hash_obj(tt[:500])])
        count+=len(rows)
        frames+=len(ds)
        steps+=len(tt)
    assert (p/'steps.u8').read_bytes()==b'1'*steps
    return dict(cases=cases,stats=dict(steps=steps,episodes=len(cases),frames=frames,rows=count,clipped=sat,packet_error=pe,
           control_error=ce,time_error=te,gap_error=w.max_gap_err,ray_error=w.max_ray_err,actor_round_error=ae,
           interval_checks=w.certificates,post_only_disagreements=mismatch,reward_checks=steps,rtg_error=re))
