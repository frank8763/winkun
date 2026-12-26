"""T1127 conditional sensor, geometry and actuator setpoint audit. No integrations."""
import sys,math,fcntl,json,traceback
from contextlib import ExitStack
from unittest.mock import patch
from copy import deepcopy
import numpy as np
import t1091_r1_exporter as x
import t1123_entry as check
O=x.RUNS/'t1127_mirror'
F=x.RUNS/'t1109_fork'
S=x.RUNS/'t1126_prefix'
C=x.RUNS/'t1123_entry'
REG=O/'STATIC_PLAN.json'
def key(p):return str(p.relative_to(x.ROOT))
def pins(p):
    assert x.sha(p/'SHA256.txt')==x.read(p/'LOCAL_READBACK.json')['sha256_list']
    return {n:h for h,n in (line.split('  ',1) for line in (p/'SHA256.txt').read_text().splitlines())}
def prior():
    a=x.read(O/'INDEPENDENT.json')
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and a['support_gate']=='PASS'
    assert a['result_sha']==x.sha(O/'RESULT.json') and x.read(O/'RESULT.json')['all_supported']
    assert x.read(O/'RESULT.json')['reg_sha']==x.sha(O/'REGISTRATION.json')
    return a
def register(g):
    prior()
    files=[O/n for n in ['INDEPENDENT.json','REGISTRATION.json','RESULT.json']]
    files.extend([C/'SHA256.txt',C/'LOCAL_READBACK.json',x.HERE/'t1127_static.py',x.HERE/'t1127_static_independent.py',
        x.HERE/'t1091_r1_cold.py',x.HERE/'t1091_r1_export_contract_validator.py',x.HERE/'t1091_r1_native_export.py',
        x.EX/'night_20261130_1201/stage1130_resources.py',x.DOC/'T1123_ENTRY_PROTOCOL.md'])
    old=pins(C)
    for p in [C/'INDEPENDENT.json',x.V1/'assets/phase10_original_scene.mjb',x.EX/'t761_shared_native_transfer/t761_geometry.py',
              *[x.HERE/n for n in ['t1123_entry.py','t1123_independent.py','t1096_geometry_audit.py','t1091_r1_export_audit.py','t946_geometry.py','t947_range.py']]]:
        assert old[key(p)]==x.sha(p),p
        files.append(p)
    assert x.read(C/'INDEPENDENT.json')['status']=='PASS_INDEPENDENT_CHECKER_AUDIT'
    for k,h in x.read(O/'REGISTRATION.json')['pins'].items():
        assert x.sha(x.ROOT/k)==h
        files.append(x.ROOT/k)
    reg=x.read(F/'REGISTRATION.json')
    assert reg['actor_sha']==x.read(O/'REGISTRATION.json')['actor']=='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    assert reg['zero']==x.sha(F/'zero/RESULT.json')==x.sha(F/'verify/RESULT.json') and reg['units']==x.sha(F/'FIELD_UNIT_MAP.json')
    for p in files:
        if key(p) in reg['sources']:assert reg['sources'][key(p)]==x.sha(p)
    fam=x.read(F/'split_manifest.json')['TRAIN']
    names=[f'{n}-W{i}-V{j}' for n in fam for i in range(2) for j in range(2)]
    assert len(fam)==8 and names==sorted(reg['cards']) and all(x.partition(n)=='TRAIN' for n in fam)
    old=pins(S)
    frames={}
    for i,n in enumerate(names):
        p=F/'physical'/f'slot{i%16}'/(n+'-B0')/'decisions.jsonl'
        assert old[key(p)]==x.sha(p)
        frames[n]=key(p)
        files.append(p)
    x.write(REG,dict(pins={key(p):x.sha(p) for p in files},frames=frames,families=fam,
       design='fixed world y reflected around pose y, no new family, no step or query',
       limits=dict(first_frames=32,forward_per_method=32,rays_per_method=1536,pairs_per_method=4160),
       resources=g.stats(),**x.identity(),**x.BASE))
def flip(c):
    out=deepcopy(c)
    y=c['pose'][1]
    for p in [*out['origin'],out['goal']]:p[1]=2*y-p[1]
    for v in out['velocity']:v[1]=-v[1]
    out['mirror']=1-c['mirror']
    return out
def scan(w,q):
    m,d=w.model,w.data
    origin=np.array([q[0]+.48,q[1],.36])
    gid=np.array([-1],dtype='i4')
    ranges=[];ids=[]
    for a in np.linspace(-.75*math.pi,.75*math.pi,48,dtype='f4'):
        direction=np.array([math.cos(float(a)),math.sin(float(a)),0.])
        r=w.mj.mj_ray(m,d,origin,direction,np.ones(6,dtype='u1'),1,int(m.geom_bodyid[23]),gid)
        ranges.append(6. if r<0 else min(6.,r))
        ids.append(w.persons.index(int(gid[0])) if 0<=r<6 and int(gid[0]) in w.persons else -1)
    return dict(ray=ranges,role=ids)
def controls(a,lim):
    z=x.physical(a,lim)
    raw,applied,clipped=x.transform(z,lim)
    return dict(center=z,raw=raw,target=applied,clip=clipped)
def compare(left,right):
    u,v=left['target'],right['target']
    return max(abs(i-j) for i,j in zip([*left['center'],*u],
           [right['center'][0],-right['center'][1],-v[1],-v[0],v[3],v[2]]))
def main(g,stack,log):
    reg=x.read(REG)
    for k,h in reg['pins'].items():assert x.sha(x.ROOT/k)==h,k
    import mujoco as mj
    from t1096_geometry_audit import IndependentWorld
    def no_step(*args,**kwargs):raise RuntimeError('integration prohibited')
    for n in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,n,no_step))
    w=IndependentWorld()
    u=prior()['arms']
    base=x.read(F/'REGISTRATION.json')['cards']
    zero=x.read(F/'zero/RESULT.json')['cards']
    units=x.read(F/'FIELD_UNIT_MAP.json')['sidecar_units']
    assert units['action_physical']==['rad/s','rad'] and units['actuator_applied']==['rad','rad','rad/s','rad/s']
    static={};cards={};pairs={};limit=None;errors=[];mismatches=0;time_diff=[];cmd_diff=[];limit_diff=[]
    for name,src in reg['frames'].items():
        g.check()
        with (x.ROOT/src).open() as f:z=json.loads(f.readline())['frame']
        q=z['qpos'];lim=zero[name]['limits'];ref=z['inner'][-1]
        assert x.digest(z)==zero[name]['initial'] and z['step']==z['time']==0 and lim['dt']==.002
        assert q[3]==1 and not any(q[4:]+z['qvel']) and q[:2]==base[name]['pose'][:2]
        assert all(v==ref for v in z['inner']) and ref['role_ids']==z['role_ids']
        limit_diff.append(float(np.max(np.abs(np.array(lim['ctrl'])-w.model.actuator_ctrlrange[lim['actuator_indices']]))))
        if limit is None:limit=lim
        assert lim==limit
        cmd=[controls(b['action'],lim) for b in u]
        cmd_diff.append(compare(*cmd))
        branches=[]
        for rev,c in enumerate((base[name],flip(base[name]))):
            assert c['layout'] in reg['families'] and c['split']=='TRAIN' and c['limit']==1800
            label=name+('_M' if rev else '_O')
            sid=name[:-3]+label[-2:]
            uid=x.digest([q,c['origin'],c['radius']])
            if sid not in static:
                assert len(log)<32
                log.append(sid)
                a=check.reset_check(w,c,q)
                static[sid]=dict(uid=uid,geometry=a,**scan(w,q))
            p=static[sid]
            assert p['uid']==uid
            s=check.schedule(c)
            delta=max(abs(a-b) for a,b in zip(p['ray'],ref['ray_m'][::-1] if rev else ref['ray_m']))
            bad=sum(a!=b for a,b in zip(p['role'],ref['role_ids'][::-1] if rev else ref['role_ids']))
            errors.append(delta);mismatches+=bad
            cards[label]=dict(card=c,geometry_id=sid,ray_max_m=delta,role_errors=bad,
                clock=s,reset_sha=zero[name]['initial'],static_pass=bool(s['roles'] and s['window'] and p['geometry']['clear'] and delta<=1e-8 and bad==0))
            branches.append(s['times'])
            if name.endswith('V1'):
                slow=cards[name[:-1]+'0'+label[-2:]]['card']
                pairs[sid]=check.admit_pair(slow,c,p['geometry'])
        time_diff.append(max(abs(a-b) for a,b in zip(*branches)))
    assert len(cards)==64 and len(pairs)==len(log)==len(static)==32
    passed=max(limit_diff)<=1e-10 and all(pairs.values()) and all(z['static_pass'] for z in cards.values()) and max(time_diff)<=1e-10 and max(cmd_diff)<=1e-10 and not any(any(a['clip']) for a in cmd)
    out=dict(status='PASS_STATIC' if passed else 'FAIL_STATIC',cards=cards,static=static,pairs=pairs,commands=cmd,limits=limit,
             max_limit_error=max(limit_diff),max_time_delta_s=max(time_diff),max_mirror_cmd_error=max(cmd_diff),max_ray_error_m=max(errors),role_mismatches=mismatches,
             static_calls=len(log),rays=len(log)*48,body_pairs=len(log)*130,physics=0,query=0,plan_sha=x.sha(REG),
             resources=g.stats(),**x.identity(),**x.BASE)
    x.write(O/'STATIC.json',out)
    print({k:v for k,v in out.items() if k not in ('cards','static','limits','pairs')},sum(pairs.values()))
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock, ExitStack() as stack:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard();log=[];mode=sys.argv[1]
        assert mode in ('plan','static')
        if mode=='static':x.write(O/'STATIC_START.json',dict(plan_sha=x.sha(REG),**x.identity()))
        else:assert not REG.exists()
        try:
            if mode=='plan':register(g)
            else:main(g,stack,log)
        except BaseException:
            x.write(O/('FAILED_'+mode+'.json'),dict(trace=traceback.format_exc(),attempts=log,**x.identity(),**x.BASE))
            raise
