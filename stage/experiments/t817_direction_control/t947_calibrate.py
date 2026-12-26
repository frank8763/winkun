"""One bounded non-integrating calibration with a second, reverse-order cold audit."""
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import sys,os,fcntl,math
import numpy as np
import t946_calibration as prev
import t947_range as sensor
from t946_calibration import fixed,base,guard,pilot,smt,t,read,write,l,end,leases,resource,old
HERE=Path(__file__).resolve()
OUT=pilot.OUT=fixed.RUNS/'t947_range'
AUTH=pilot.AUTH=base.DOC/'T947_RANGE_AUTHORIZATION.json'
PROTO=base.DOC/'T947_RANGE_PROTOCOL.md'
LAST=prev.OUT/'LOCAL_READBACK_FINAL.json'
ORDER=['zero','verify','main','audit','close']

def cards():
    cases=[]
    for group,levels in [('original',prev.LEVELS),('mm',[-.004,-.001,.001,.004])]:
        for j in [11,12,13,1]:
            for a in [0,1]:
                for s in [-1,1]:
                    for g in levels:
                        cases.append([group,3 if j==1 and a==1 else j,a,s,g,0])
    for j in [11,12,13]:
        for yaw in [-27,27]:
            for s in [-1,1]:
                for g in [-.004,-.001,0.,.001,.004]:cases.append(['tilt',j,0,s,g,yaw])
    assert len(cases)==204
    return cases

def register():
    assert not OUT.exists() and not AUTH.exists()
    t.check_receipt(LAST)
    last=read(prev.AUTH);leases.verify_inputs(last)
    prior=read(prev.OUT/'audit/RESULT.json')
    assert prior['state']=='AUDIT_PASS' and not prior['qualified']
    starts=[read(f) for f in prev.OUT.rglob('START.json')]
    assert all(fixed.base.service.startticks(r['pid'])!=r['ticks'] for r in starts)
    pins=last['inputs'].copy()
    for f in [HERE,PROTO,Path(sensor.__file__),LAST,prev.AUTH,prev.OUT/'main/RESULT.json',prev.OUT/'audit/RESULT.json',
              Path(l.__file__),Path(smt.team.__file__)]:
        pins[base.pin(f)]=fixed.sha(f)
    design=dict(inputs=pins,cases=cards(),roles=ORDER,resource=resource(),previous_exited=starts,workers=smt.topology(),
                controls=204,stress=87,physics=0,actor=0,optimizer=0,wall_seconds=1800,max_bytes=32*2**20,
                tolerance=.002,global_panel=False)
    leases.verify_inputs(design)
    write(AUTH,design);OUT.mkdir()
    print('T947 REGISTERED',len(pins),fixed.sha(AUTH))

def setup(stack):
    sys.path.insert(0,str(base.ref.GEOMETRY.parent))
    import mujoco as mj
    from t761_geometry import refit_world
    for fn in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,fn,base.core.forbid))
    m,d=prev.model(mj)
    leaves={int(m.bvh_nodeid[n]):n for n in range(int(m.body_bvhnum[0])) if (m.bvh_child[n]==-1).all()}
    def move(j,pos):
        m.geom_pos[j]=pos
        m.bvh_aabb[leaves[j],:3]=pos
    for j in range(1,22):move(j,[20.+j*5,40.,.25])
    for j,r in enumerate(prev.RADII,11):m.geom_size[j,:2]=r,.25
    refit_world(m,[11,12,13])
    return mj,m,d,move,refit_world

def controls(indices,cases,cold):
    out={}
    with ExitStack() as stack:
        mj,m,d,move,refit=setup(stack)
        ids=prev.bodies(m)
        for k in indices:
            guard()
            group,j,a,s,g,yaw=cases[k]
            i=23 if a==0 else (25 if s==1 else 27)
            angle=math.radians(yaw)
            d.qpos[3:7]=[math.cos(angle/2),0,0,math.sin(angle/2)]
            off=.09 if yaw else (0. if a==0 else .30)
            r=m.geom_size[j,a] if j<11 else m.geom_size[j,0]
            u=s*((.43 if a==0 else .305)+r+g)
            x,y=(off,u) if a else (u,off)
            if cold:
                c=complex(x,y)*complex(math.cos(angle),math.sin(angle))
                xy=[c.real,c.imag]
            else:
                xy=[x*math.cos(angle)-y*math.sin(angle),x*math.sin(angle)+y*math.cos(angle)]
            move(j,[*xy,.25]);refit(m,[11,12,13]);mj.mj_forward(m,d)
            assert not d.time and np.array_equal(d.qpos[:3],m.qpos0[:3])
            hits=prev.contacts(d)
            active=sorted(n for n in ids if (n,j) in hits)
            rows={n:sensor.measure(mj,m,d,n,j,hits,cold) for n in ids}
            target=rows[i]['gap'];gap=min(v['gap'] for v in rows.values())
            raw=rows[i]['raw'];initial=min(v['raw'] for v in rows.values())
            if cold:
                axis=d.geom_xmat[23].reshape(3,3)[:,a]
                offset=abs((d.geom_xpos[j]-d.geom_xpos[i])@axis)
                assert abs(offset-r-(m.geom_size[i,0] if not a else m.geom_size[i,1])-g)<1e-10
            def accept(pair):
                signs=(not active and min(pair)>0 if g>0 else i in active and max(pair)<0 if g<0 else True)
                return bool(signs and max(abs(v-g) for v in pair)<=.002)
            row=dict(group=group,part=i,obstacle=j,expect=g,yaw=yaw,xy=xy,active=active,
                     target=target,gap=gap,raw=raw,raw_min=initial,method=rows[i]['method'],
                     passed=accept([target,gap]),raw_passed=accept([raw,initial]),
                     error=max(abs(target-g),abs(gap-g)))
            if group=='original':
                ref=read(prev.OUT/'main/RESULT.json')['controls'][f'{j}_{a}_{s}_{g}']
                assert ref['raw_target']==raw and ref['contact']==active and ref['raw_min']==initial
                if not ref['passed']:row['passed'] &= row['error']<=.0001
            out[str(k)]=row
            move(j,[20.+j*5,40.,.25])
    return out

def worker(work,design,role,i):
    assert role=='main'
    return controls(range(i,204,16),design['cases'],False)

def pressure(cold):
    with ExitStack() as stack:
        mj,*_=setup(stack)
        stack.enter_context(patch.object(prev.geo,'measure',sensor.measure))
        rows=prev.stress(mj,cold)
        ref=read(prev.OUT/'main/RESULT.json')['stress']
        for k,v in rows.items():
            if v is None:
                assert ref[k] is None
                continue
            q=ref[k];assert all(v[n]==q[n] for n in ('step','person','part','raw','contact'))
            v['passed']=bool(v['raw']==0 and not v['contact'] and q['proof']['lo']-1.e-8<=v['gap']<=q['proof']['hi']+1.e-8)
        return rows

def execute(work,d,role):
    if role in ('zero','verify'):
        with ExitStack() as stack:
            mj,m,data,*_=setup(stack)
            assert not data.time and d['cases']==cards()
            info=dict(mjb=fixed.sha(prev.MJB),bodies=prev.bodies(m),engine=mj.__version__,cpus=smt.topology(),cases=len(cards()))
            if role=='verify':assert info==end('zero')
            return info
    cold=role=='audit'
    if cold:
        rows=controls(reversed(range(204)),d['cases'],True)
    else:
        slots=smt.supervise(work,d,role,HERE)
        rows={k:v for i,part in enumerate(slots) for k,v in part.items() if int(k)%16==i}
    assert set(rows)==set(map(str,range(204)))
    points=pressure(cold);found=[v for v in points.values() if v]
    assert len(found)==87
    groups={}
    for group in ('original','mm','tilt'):
        z=[r for r in rows.values() if r['group']==group]
        groups[group]=dict(n=len(z),passed=sum(r['passed'] for r in z),raw_passed=sum(r['raw_passed'] for r in z),
                           max_mm=max(r['error'] for r in z)*1000)
    ok=all(v['passed'] for v in [*rows.values(),*found])
    counts=dict(groups=groups,stress_passed=sum(v['passed'] for v in found),stress=len(found),physics=0,actor=0,optimizer=0,missing=0)
    if not cold:return dict(qualified=ok,counts=counts,rows=rows,stress=points)
    source=end('main')
    assert source['rows']==rows and source['stress']==points and source['qualified']==ok and source['counts']==counts
    for i,cpu in enumerate(smt.CPUS):
        f=OUT/'main'/f'slot{i}'
        assert read(f/'START.json')['cpu']==cpu
        assert end(f'main/slot{i}')=={str(k):rows[str(k)] for k in range(i,204,16)}
    return dict(state='AUDIT_PASS',qualified=ok,counts=counts,main_sha=fixed.sha(OUT/'main/RESULT.json'),resource=resource())
def run(role):
    resource()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d)
    if role!='zero':end(ORDER[ORDER.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and a['main_sha']==fixed.sha(OUT/'main/RESULT.json')
        files=[HERE,Path(sensor.__file__),AUTH,PROTO,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['max_bytes']-100000
        t.receipt(files,OUT/'LOCAL_READBACK.json');print('READBACK',len(files),a['qualified']);return
    work=OUT/role
    r=l.record(work,lambda:execute(work,d,role))
    print(role,r.get('qualified'),r.get('counts','OK'),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':smt.worker(sys.argv[2],int(sys.argv[3]),worker)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(sys.argv[1])
