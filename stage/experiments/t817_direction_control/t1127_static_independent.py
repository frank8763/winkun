"""Independent geometry bounds, analytic beam-circle intersections and differential commands."""
from pathlib import Path
import json,math,hashlib,struct,traceback,fcntl
from contextlib import ExitStack
from unittest.mock import patch
import t1091_r1_exporter as x
import t1091_r1_cold as cold
from t1123_independent import check_world,planned
O=x.RUNS/'t1127_mirror'
F=x.RUNS/'t1109_fork'
def scalar_ray(card,i):
    # Sensor ray in the horizontal plane, at z=.36 within each upright cylinder.
    th=struct.unpack('f',struct.pack('f',math.pi*(1.5*i/47-.75)))[0]
    dx,dy=math.cos(th),math.sin(th)
    best,role=6.,-1
    for j,((px,py),rad) in enumerate(zip(card['origin'],card['radius'])):
        rx=px-card['pose'][0]-.48
        ry=py-card['pose'][1]
        dot=rx*dx+ry*dy
        disc=rad**2-(rx*dy-ry*dx)**2
        if disc<0:continue
        hit=dot-math.sqrt(disc)
        if 0<=hit<best:best,role=hit,j
    return best,role
def check_reflection(original,mirror):
    fixed=set(original)-{'goal','origin','velocity','mirror'}
    assert set(original)==set(mirror) and all(original[k]==mirror[k] for k in fixed)
    assert original['mirror']+mirror['mirror']==1 and len(mirror['origin'])==len(mirror['velocity'])==5
    for a,b in zip([original['goal'],*original['origin']],[mirror['goal'],*mirror['origin']]):
        assert a[0]==b[0] and abs((a[1]+b[1])/2-original['pose'][1])<=1e-12
    for a,b in zip(original['velocity'],mirror['velocity']):assert a[0]==b[0] and a[1]==-b[1]
    assert original['pose'][2]==0 and original['limit']==1800
    assert original['split']=='TRAIN' and int(hashlib.sha256(('T1091-R1-layout-split-v1|'+original['layout']).encode()).hexdigest(),16)%100<60
def is_pair(a,b):
    if a['speed']!=0 or b['speed']!=1:return False
    if any(a[k]!=b[k] for k in a if k not in ('speed','velocity')):return False
    va,vb=a['velocity'],b['velocity']
    if va[0]!=vb[0] or va[2:]!=vb[2:]:return False
    return va[1][0]==vb[1][0]==0 and 0<va[1][1]/vb[1][1]<1
def run(g,log,stack):
    auth=x.read(O/'STATIC_PLAN.json')
    for k,h in auth['pins'].items():assert hashlib.sha256((x.ROOT/k).read_bytes()).hexdigest()==h,k
    assert x.read(O/'INDEPENDENT.json')['support_gate']=='PASS'
    result=x.read(O/'STATIC.json')
    assert result['plan_sha']==x.sha(O/'STATIC_PLAN.json')
    import mujoco as mj
    from t1091_r1_export_audit import World
    def banned(*args,**kwargs):raise RuntimeError('no integration')
    for method in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,method,banned))
    world=World()
    src=x.read(F/'REGISTRATION.json')['cards']
    zero=x.read(F/'verify/RESULT.json')['cards']
    units=x.read(F/'FIELD_UNIT_MAP.json')
    cold.check_units(units)
    assert units['sidecar_units']['actuator_applied']==['rad','rad','rad/s','rad/s']
    assert sorted(set(c['layout'] for c in src.values()))==auth['families']
    data={};bounds={};rays={};commands=[];ldiff=[];role_bad=0;ray_err=[];clk=[];timed=[];joints=[];pairs={}
    for name in sorted(src):
        g.check()
        with (x.ROOT/auth['frames'][name]).open() as f:row=json.loads(next(f))
        z=row['frame']
        assert row['k']==0 and cold.hash_obj(z)==zero[name]['initial'] and z['time']==z['step']==0
        assert z['qpos'][3:]==[1.]+[0.]*(len(z['qpos'])-4) and set(z['qvel'])=={0.}
        assert z['qpos'][:2]==src[name]['pose'][:2]
        lim=zero[name]['limits']
        assert lim==result['limits'] and lim['dt']==1/500 and len(lim['actuator_indices'])==4
        ldiff.extend(abs(v-world.m.actuator_ctrlrange[i][j]) for i,p in zip(lim['actuator_indices'],lim['ctrl']) for j,v in enumerate(p))
        ctrl=[]
        for i,t in enumerate([-.90,.90]):
            a=struct.unpack('ff',struct.pack('ff',.76,t))
            w,raw,app,clip=cold.action(a,lim)
            stored=result['commands'][i]
            assert clip==stored['clip']
            for y,k in [(w,'center'),(raw,'raw'),(app,'target')]:
                commands.extend(abs(s-v) for s,v in zip(stored[k],y))
            ctrl.append((w,app,clip))
        (p,l,c),(q,r,d)=ctrl
        joints.append(not any(c+d) and max(abs(p[0]-q[0]),abs(p[1]+q[1]),abs(l[0]+r[1]),abs(l[1]+r[0]),abs(l[2]-r[3]),abs(l[3]-r[2]))<=1e-10)
        assert result['cards'][name+'_O']['card']==src[name]
        other=result['cards'][name+'_M']['card']
        check_reflection(src[name],other)
        sides=[]
        for suffix,c in [('_O',src[name]),('_M',other)]:
            tag=name+suffix;sid=name.rsplit('-',1)[0]+suffix
            entry=result['cards'][tag]
            assert entry['geometry_id']==sid and entry['reset_sha']==zero[name]['initial']
            if sid not in bounds:
                assert len(log)<32
                log.append(sid)
                bounds[sid]=check_world(world,c,z['qpos'])
                rays[sid]=[scalar_ray(c,i) for i in range(48)]
                got=result['static'][sid]
                for i,cert in enumerate(bounds[sid]):
                    proof=got['geometry']['obstacles'][i]
                    assert min(cert['lower_mm'],1000.)<=proof['min_mm']+1e-5
                    assert (cert['state']=='clear')==proof['passed']
                assert len(got['role'])==len(got['ray'])==48
                for (a,b),h,v in zip(rays[sid],got['ray'],got['role']):
                    ray_err.append(abs(a-h));role_bad+=int(v!=b)
            else:
                other_entry=result['cards'][name[:-1]+'0'+suffix]
                assert other_entry['card']['origin']==c['origin'] and other_entry['card']['radius']==c['radius']
                pairs[sid]=is_pair(other_entry['card'],c) and other_entry['clock']['roles'] and other_entry['clock']['window']
            seq=rays[sid][::-1] if suffix=='_M' else rays[sid]
            ref=z['inner'][0]
            dr=max(abs(u-v[0]) for u,v in zip(ref['ray_m'],seq))
            bad=sum(int(u!=v[1]) for u,v in zip(ref['role_ids'],seq))
            ray_err.append(dr);role_bad+=bad
            times,roles,window=planned(c)
            sides.append(times)
            clk.extend(abs(i-j) for i,j in zip(times,entry['clock']['times']))
            assert entry['clock']['roles']==roles and entry['clock']['window']==window
            ok=roles and window and all(b['state']=='clear' for b in bounds[sid])
            if sid in pairs:pairs[sid]=pairs[sid] and ok
            data[tag]=dict(times=times,passed=ok and dr<=1e-8 and bad==0)
            assert entry['static_pass']==data[tag]['passed']
        timed.append(max(abs(i-j) for i,j in zip(*sides)))
    assert len(log)==32 and len(data)==64 and len(pairs)==32 and result['pairs']==pairs
    assert max(commands)<=1e-10 and max(clk)<=1e-10 and max(ray_err)<=1e-8 and role_bad==0
    passed=all(joints) and max(ldiff)<=1e-10 and max(timed)<=1e-10 and all(pairs.values()) and all(v['passed'] for v in data.values())
    assert passed==(result['status']=='PASS_STATIC')
    out=dict(status='PASS_INDEPENDENT_STATIC_AUDIT',entry='PASS' if passed else 'FAIL',
        checked_cards=data,matched_pairs=pairs,bounds=bounds,min_lower_mm=min(z['lower_mm'] for group in bounds.values() for z in group),
        rays=len(rays)*48,pairs_checked=130*len(bounds),static_calls=len(log),max_ray_error_m=max(ray_err),role_errors=role_bad,
        max_clock_error_s=max(clk),max_time_mirror_error_s=max(timed),max_control_error=max(commands),max_limit_error=float(max(ldiff)),no_clips_and_symmetric=sum(joints),
        physics=0,query=0,static_sha=x.sha(O/'STATIC.json'),resources=g.stats(),**x.identity(),**x.BASE)
    x.write(O/'STATIC_INDEPENDENT.json',out)
    print({k:v for k,v in out.items() if k not in ('bounds','checked_cards','matched_pairs')})
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock,ExitStack() as stack:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard();log=[]
        x.write(O/'STATIC_AUDIT_START.json',dict(static_sha=x.sha(O/'STATIC.json'),**x.identity()))
        try:run(g,log,stack)
        except BaseException:
            x.write(O/'FAILED_STATIC_AUDIT.json',dict(attempts=log,trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
