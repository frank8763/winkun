"""Independent T1122 post-rejection audit. No imports from preflight or analytic scripts."""
import json
import math
import struct
import traceback
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t1091_r1_exporter as x

V=x.RUNS/'t1122_local_action_preflight_v2'
U=x.RUNS/'t1122_local_action_preflight'
O=V/'geometry_audit'


def blocked(*args,**kwargs):
    raise RuntimeError('no integration')


def audit(g,log):
    import mujoco as mj
    from t1096_geometry_audit import IndependentWorld
    reg=x.read(O/'REGISTRATION.json')
    for p,h in reg['pins'].items():
        g.check()
        assert x.sha(x.ROOT/p)==h
    designs=[x.read(U/'RESULT.json'),x.read(V/'FAILURE_RECEIPT.json')]
    cards={k:c for r in designs for k,c in r['cards'].items()}
    assert len(cards)==16
    world=IndependentWorld()
    m,d=world.model,world.data
    chassis=m.geom('chassis_collision').id
    assert chassis in world.parts and m.geom_type[chassis]==mj.mjtGeom.mjGEOM_BOX
    with np.load(x.V1/'assets/phase10_original_scene_state.npz',allow_pickle=False) as f:
        base=f['qpos'].copy()
    assert .10<base[2]<.40
    evidence={}
    for name,c in sorted(cards.items()):
        g.check(True)
        world.reset(c)
        q=base.copy()
        q[:2]=c['pose'][:2]
        q[3:7]=[1,0,0,0]
        assert c['pose'][2]==0
        log.append(name)
        assert len(log)<=16
        world.at(c,q,0)
        assert d.time==0 and np.array_equal(q,d.qpos)
        assert np.allclose(d.geom_xmat[chassis],np.eye(3).ravel(),atol=1e-14,rtol=0)
        contacts=world.contacts()
        gaps=[]
        hits=[]
        for j in world.persons[:2]:
            assert np.allclose(d.geom_xmat[j],np.eye(3).ravel(),atol=1e-14,rtol=0)
            diff=abs(d.geom_xpos[j]-d.geom_xpos[chassis])-m.geom_size[chassis]
            assert diff[2]<m.geom_size[j,1] and max(diff[:2])>0
            gap=1000*(np.linalg.norm(np.clip(diff[:2],0,None))-m.geom_size[j,0])
            gaps.append(float(gap))
            hits.append((chassis,j) in contacts)
        def y(idx,sec):
            return c['origin'][idx][1]+sec*c['velocity'][idx][1]
        left,right=0.,32.
        assert (y(0,left)-y(1,left))*(y(0,right)-y(1,right))<0
        for _ in range(60):
            t=(left+right)*.5
            if (y(0,t)-y(1,t))*(y(0,0)-y(1,0))>0:
                left=t
            else:
                right=t
        def proxy(k):
            dy=y(0,k/500)-y(1,k/500)
            dx=c['origin'][0][0]-c['origin'][1][0]
            return math.hypot(dx,dy)*1000-650
        val,tick=min((proxy(k),k) for k in range(c['limit']+1))
        evidence[name]=dict(chassis_contacts=hits,gap_mm=gaps,meet_s=right,
            in_window=right<=c['limit']/500,screen_mm=val,closest_tick=tick,
            second_x_mm=1000*(c['origin'][1][0]-d.geom_xpos[chassis,0]))
    cloud=set(map(tuple,x.read(x.RUNS/'t1098_readout/preflight/support_contract.json')['train_actions']))
    nearest=[]
    for a in cloud:
        g.check()
        nearest.append(min(math.dist(a,b) for b in cloud if b!=a))
    radius=sorted(nearest)[(95*len(cloud)+99)//100-1]
    dist=[min(math.dist(struct.unpack('<ff',struct.pack('<ff',*a)),b) for b in cloud) for a in designs[1]['actions']]
    prior=x.read(O/'ANALYTIC.json')
    assert prior['pid']!=x.identity()['pid'] and prior['registration']==x.sha(O/'REGISTRATION.json')
    assert set(evidence)==set(prior['cards'])
    err=0.
    for k,r in evidence.items():
        z=prior['cards'][k]
        assert z['overlap']==r['chassis_contacts']
        err=max(err,max(abs(a-b) for a,b in zip(z['gap_mm'],r['gap_mm'])))
        assert abs(z['meet_s']-r['meet_s'])<1e-12 and z['in_window']==r['in_window']
        assert abs(z['screen_mm']-r['screen_mm'])<1e-9 and z['closest_tick']==r['closest_tick']
        assert abs(z['second_x_mm']-r['second_x_mm'])<1e-9
    assert err<=1e-6
    assert abs(prior['support']['radius']-radius)<1e-12
    assert max(abs(a-b) for a,b in zip(dist,prior['support']['distances']))<1e-12
    assert sum(v<=radius for v in dist)==prior['support']['inside']
    stats={}
    for n,r in enumerate(designs,1):
        group=[evidence[k] for k in r['cards']]
        stats[f'v{n}']=dict(cards=len(group),front_chassis_contact=sum(z['chassis_contacts'][0] for z in group),
           second_chassis_contact=sum(z['chassis_contacts'][1] for z in group),
           second_ahead=sum(z['second_x_mm']>0 for z in group),
           in_window=sum(z['in_window'] for z in group),
           meeting_s=[fn(z['meet_s'] for z in group) for fn in (min,max)],
           second_chassis_mm=[fn(z['gap_mm'][1] for z in group) for fn in (min,max)])
    out=dict(status='PASS_INDEPENDENT_STATIC_AUDIT',decision='STOP_BEFORE_PHYSICAL',
             cards=evidence,summary=stats,static_forwards=len(log),physics=0,episodes=0,
             chassis_max_error_mm=err,train_nearest=dist,radius=radius,
             witness='isolated initial chassis contact only, no integrated trajectories or policy calls',
             analytic_sha=x.sha(O/'ANALYTIC.json'),resources=g.stats(),**x.BASE,**x.identity())
    x.write(O/'INDEPENDENT.json',out)
    print(json.dumps([stats,err,dist,g.stats()]))


if __name__=='__main__':
    with x.locked(),ExitStack() as stack:
        g=x.Guard()
        assert (O/'ANALYTIC.json').is_file() and not (O/'COLD_START.json').exists()
        x.write(O/'COLD_START.json',dict(**x.identity(),**x.BASE))
        log=[]
        try:
            import mujoco as mj
            for name in ('mj_step','mj_step1','mj_step2'):
                stack.enter_context(patch.object(mj,name,blocked))
            audit(g,log)
        except Exception:
            x.write(O/'ERROR_COLD.json',dict(attempted=log,trace=traceback.format_exc(),**x.identity()))
            raise
