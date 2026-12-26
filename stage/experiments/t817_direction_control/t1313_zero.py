"""T1313. Only native t=0 observations. Never call an environment step."""
from t1178_control import *
from t1240_response import resource, compare
from unittest.mock import patch
import numpy as np
PRE=R/'t1312_k6_interface'
OLD=R/'t1172_train_vertex/REGISTRATION.json'

class Guard:
    def __init__(self,out):
        self.out=out
        self.parent=load(out/'REGISTRATION.json')
        self.start=time.monotonic()
        self.last=0.
    def check(self,force=False):
        t=time.monotonic()
        if force or t-self.last>.08:
            self.last=t
            assert t-self.start<145 and os.sched_getaffinity(0)=={14}
            assert os.getppid()==self.parent['pid'] and ticks(os.getppid())==self.parent['ticks']
            resource(self.out)

def invariants(s):
    d=s.env.data
    assert s.steps==s.env.step_count==d.time==0
    return hashlib.sha256(b''.join(a.tobytes() for a in (d.qpos,d.qvel,d.ctrl,d.act,d.qacc_warmstart,s.env.model.geom_pos))).hexdigest()

def inspect_start(out,role):
    import t1097_returns as g
    cold=role=='INDEPENDENT'
    assert not os.getenv('CUDA_VISIBLE_DEVICES')
    if cold:assert not (out/'MAIN_START.json').exists()
    guard=Guard(out)
    prev=load(OLD)
    cards=prev['cards']
    src=PRE/('COLD_IO.json' if cold else 'MAIN_IO.json')
    assert sha(src)==load(PRE/'SEAL.json')['files'][rel(src)]
    z=load(src)
    assert not z['labels_read']
    z=z['data']
    assert set(z['starts'])==set(cards)==set(prev['initial']) and len(cards)==32
    if cold:
        from t1093_gru import step
        weights=load(g.ACT)['models']['ordinary_remaining']['state']
        digest=hashlib.sha256()
        for key in sorted(weights):
            digest.update(key.encode())
            digest.update(np.asarray(weights[key],dtype='<f8').tobytes())
        assert digest.hexdigest()==g.HASH==prev['actor_sha']
    else:
        weights=g.state()
        assert g.net.digest(weights)==prev['actor_sha']==g.HASH
    work=out/(role+'_native')
    work.mkdir()
    starts={};items={};errors=[];denied=[]
    def forbid(*a,**kw):
        denied.append('step')
        raise AssertionError('T1313 forbids integration')
    def design():return cards
    guard.check(True)
    with patch.object(g,'design',design),patch.object(g.x,'design',design),g.native(work,guard,True,14) as engine,contextlib.ExitStack() as stack:
        for key in ('mj_step','mj_step1','mj_step2'):
            stack.enter_context(patch.object(engine[3],key,forbid))
        if cold:
            from t1096_cold import Replay
            world=Replay()
        for name in sorted(cards):
            guard.check(True)
            sub=work/name
            sub.mkdir()
            with g.n.session(engine,sub,name,guard) as (s,lim):
                before=invariants(s)
                ids=[s.env.model.geom(key).id for key in engine[1].NAMES]
                f=g.n.frame(s,[g.n.raw(s,engine[3],ids)]*4,lim)
                assert f['time']==f['step']==0 and len(f['packet'])==120 and lim['dt']==.002
                if cold:
                    world.reset(cards[name])
                    world.check_frame(f)
                    errors.append(g.cold.packet(f))
                    _,u=step(weights,np.zeros(24),np.asarray(f['packet']))
                    a=u.astype('<f4').tolist()
                    h=g.cold.hash_obj(f)
                else:
                    q=g.actor(weights)
                    a=q.step(np.array(f['packet'])).tolist()
                    assert g.net.digest(g.net.export(q.net))==g.HASH and len(q.draws)==1
                    h=g.x.digest(f)
                rec=dict(initial=h,scene=s.scene,limits=lim,action=a)
                assert rec==prev['initial'][name] and z['starts'][name][:2]==[h,a]
                for j in z['jobs']:
                    if j['name']!=name:continue
                    i=j['id']
                    assert i not in items and j['hist']==z['starts'][name][2]
                    if cold:
                        center=g.cold.action(j['a'],lim)[0]
                    else:
                        steer,wheel,*_=s.env._policy_to_commands(np.asarray(j['a'],dtype='<f4'))
                        center=[float(wheel),float(steer)]
                    items[i]=[j,center]
                assert invariants(s)==before and not denied
                starts[name]=dict(proof=rec,unchanged=before)
        guard.check(True)
    assert not denied and len(starts)==32 and sorted(items)==list(range(760))
    audit=None
    if cold:
        assert len(errors)==32 and max(errors)<=3e-7 and world.max_ray_err<=1e-9
        audit=dict(rays=32*48,role_checks=32*48,packet_values=32*120,packet_error=max(errors),
                   ray_error=world.max_ray_err,per_packet=errors)
    return dict(data=dict(starts=starts,items=[items[i] for i in range(760)],weights=g.HASH),
                source=sha(src),reconstruction=audit,native_resets=32,step_attempts=len(denied),read_peer=False)

def cross(out):
    from t1290_motion import poolmap
    left,right=[load(out/(p+'.json')) for p in ('INDEPENDENT','MAIN')]
    assert left['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    assert all(not v['read_peer'] and not v['labels_read'] for v in [left,right])
    assert left['reconstruction']['rays']==1536
    stats=compare(left['data'],right['data'])
    assert stats['max_error']<=1e-10
    ref=load(PRE/'COLD_IO.json')['data']
    starts=right['data']['starts']
    rows=right['data']['items']
    def identify(i):
        j,c=rows[i]
        assert j==ref['jobs'][i] and j['id']==i and j['branch']==3000+i and j['slot']==i%14
        assert j['hist']==ref['starts'][j['name']][2]
        assert np.asarray(j['a'],dtype='<f4').tolist()==j['a'] and max(map(abs,j['a']))<=1
        assert max(abs(u-v) for u,v in zip(c,ref['ctrl'][i][0],strict=True))<=1e-10
        return j['hist'],*j['a']
    keys=poolmap(list(range(760)),identify,out)
    assert len(set(keys))==len(rows)==760 and len(set(k[0] for k in keys))==32
    assert len({j['site'] for j,c in rows})==253
    resource(out)
    import torch as t
    assert t.cuda.is_available()
    def array(x):return t.tensor(x,dtype=t.float64,device='cuda')
    limits=[starts[j['name']]['proof']['limits'] for j,c in rows]
    x=array([j['a'] for j,c in rows])
    w,theta=array([c for j,c in rows]).unbind(1)
    lim=array([[v['wheel'],v['steer']] for v in limits])
    expected=t.stack([lim[:,0]*((x[:,0]+1)/2).square(),lim[:,1]*x[:,1]],1)
    delta=(expected-t.stack([w,theta],1)).abs().max().item()
    assert delta<=1e-10
    # Derive the four actuator targets from the native two-command outputs.
    z=theta.tan(); k=z*.45
    raw=t.stack([t.atan2(z,1-k),t.atan2(z,1+k),w*(1-2*k),w*(1+2*k)],1)
    mx=array([v['ctrl'] for v in limits])
    clipped=raw.clamp(min=mx[:,:,0],max=mx[:,:,1])
    controls=compare([[a,b,c] for a,b,c in zip(raw.tolist(),clipped.tolist(),(raw!=clipped).tolist())],
                     [r[1:] for r in ref['ctrl']])
    assert controls['max_error']<=1e-10 and not (raw!=clipped).any().item()
    resource(out)
    return dict(stats=stats,center_error=delta,controls=controls,clipped=0,device=t.cuda.get_device_name(),
                unique_histories=len(set(k[0] for k in keys)),sites=253,proposals=len(keys),
                seals={p:sha(out/(p+'.json')) for p in ['INDEPENDENT','MAIN']})
