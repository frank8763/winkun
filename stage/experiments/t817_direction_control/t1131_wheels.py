"""T1131 post hoc footprint contrast. Two pre-action poses per trajectory, no replay."""
from contextlib import ExitStack
from pathlib import Path
from collections import Counter
import os,sys,time,fcntl,traceback,json
import numpy as np
import t1091_r1_exporter as x
R=x.RUNS;T=R/'t1130_turn';O=R/'t1131_clearance';PLAN=O/'WHEEL_PLAN.json'
def rel(p):return str(p.relative_to(x.ROOT))
def past(z):
    fp=Path('/proc',str(z['pid']),'stat')
    assert not fp.exists() or int(fp.read_text().rsplit(')',1)[1].split()[19])!=z['ticks']
def register(g):
    assert not list(O.glob('WHEEL*'))
    a=x.read(O/'INDEPENDENT.json');past(a)
    assert a['status']=='PASS_RECONSTRUCTION' and a['result']==x.sha(O/'RESULT.json') and not a['unknown']
    issued=x.read(O/'REGISTRATION.json')
    assert a['reg']==x.sha(O/'REGISTRATION.json') and x.sha(O/'CASES.json')==x.read(O/'RESULT.json')['sha']['CASES']
    files=[O/k for k in ['REGISTRATION.json','RESULT.json','INDEPENDENT.json','CASES.json','GROUPS.json','PAIRS.json']]
    files.extend([x.DOC/'T1131_WHEEL_NOTE.md',x.HERE/'t1131_wheels.py',x.HERE/'t1131_wheels_independent.py',T/'REGISTRATION.json',T/'SHA256.txt',
                  R/'t1128_factory/ASSEMBLY_CONTRACT.json',R/'t1128_factory/patched.mjb',R.parent/'t444_paired_retention/geometry.mjb.gz'])
    files.extend(x.HERE/(name+'.py') for name in ['t1091_r1_exporter','t1098_fit','t1098_data','t1093_gpu','t1128_guard'])
    prior={k.split('  ',1)[1]:k[:64] for k in (T/'SHA256.txt').read_text().splitlines()}
    paths={k:str(Path(v).with_name('decisions.jsonl')) for k,v in issued['paths'].items()}
    assert len(paths)==192 and set(paths.values())=={k for k in prior if k.endswith('/decisions.jsonl')}
    for p in files:
        if rel(p) in issued['pins']:assert x.sha(p)==issued['pins'][rel(p)]
    for k in paths.values():
        g.check();p=x.ROOT/k
        assert x.sha(p)==prior[k];files.append(p)
    import t1128_guard as guard
    m=guard.load_baseline()
    guard.require_assembly(m,x.read(R/'t1128_factory/ASSEMBLY_CONTRACT.json'))
    spec=[]
    for i in [29,31]:
        bid=int(m.geom_bodyid[i]);j=int(m.body_jntadr[bid])
        assert m.body_parentid[bid]==m.geom_bodyid[23] and m.geom_type[i]==5
        assert list(m.geom_pos[i])==[0,0,0] and list(m.jnt_pos[j])==[0,0,0] and list(m.jnt_axis[j])==[0,1,0]
        spec.append([*m.body_pos[bid,:2].tolist(),*m.geom_size[i,:2].tolist()])
    assert spec==[[-.3,.27,.12,.035],[-.3,-.27,.12,.035]]
    x.write(PLAN,dict(pins={rel(p):x.sha(p) for p in files},paths=paths,wheels=spec,targets=384,prediction_times=57600,
      seconds=210,post_hoc=True,physics=0,policy_queries=0,resources=g.stats(),**x.identity(),**x.BASE))
def profile(rows,indices):
    v=[rows[k] for k in indices]
    out=dict(n=len(v))
    for task in ['rear','either']:
        z=[r[task] for r in v]
        out[task]=dict(before=dict(Counter(u['before'] for u in z)),after=dict(Counter(u['after'] for u in z)),
          lead100=sum(u['after']=='TP' and u['actual']>=700 for u in z),
          added=sum(u['after']=='FP' and u['before']!='FP' for u in z),
          lost=sum(u['after']!='TP' and u['before']=='TP' for u in z),
          corrected=dict(Counter(r['part'] for r in v if r[task]['before']=='FN' and r[task]['after']=='TP')))
    return out
def run(g,stack):
    from t1098_fit import Device
    plan=x.read(PLAN);past(plan)
    for k,h in plan['pins'].items():
        g.check();assert x.sha(x.ROOT/k)==h
    x.write(O/'WHEEL_START.json',dict(plan=x.sha(PLAN),**x.identity(),**x.BASE))
    for p in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        f=stack.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cases=x.read(O/'CASES.json');cards=x.read(T/'REGISTRATION.json')['cards']
    coords=[];meta=[];order=sorted(cases)
    for k in order:
        g.check()
        with (x.ROOT/plan['paths'][k]).open() as f:
            for _ in range(5):next(f)
            ds=[json.loads(next(f)) for _ in range(2)]
        assert [r['k'] for r in ds]==[5,6] and all(r['frame']['step']==100*r['k'] and abs(r['frame']['time']-r['k']*.2)<1e-10 for r in ds)
        coords.append([r['frame']['qpos'][:7] for r in ds])
        n=k.split(':')[0];c=cards[n]
        meta.append([*c['origin'][1],*c['velocity'][1],c['radius'][1]])
    dev=Device(g);t=dev.t;stack.enter_context(t.inference_mode());dev.check()
    q=dev.tensor(coords);person=dev.tensor(meta)
    w,i,j,l=q[:,:,3:].unbind(2)
    yaw=t.atan2(2*(w*l+i*j),1-2*(j*j+l*l))
    change=yaw[:,1]-yaw[:,0]
    dt=dev.tensor(np.arange(1,301))[None,:]*.002
    angle=yaw[:,1:]+dt*t.atan2(change.sin(),change.cos())[:,None]*5
    car=q[:,1:,:2]+(q[:,1:,:2]-q[:,:1,:2])*dt[:,:,None]*5
    post=person[:,None,:2]+(1.2+dt[:,:,None])*person[:,None,2:4]
    dx,dy=(post-car).unbind(2)
    u=angle.cos()*dx+angle.sin()*dy;v=angle.cos()*dy-angle.sin()*dx
    def distance(x0,y0,hx,hy):
        a=(u-x0).abs()-hx;b=(v-y0).abs()-hy
        return t.hypot(a.clamp_min(0),b.clamp_min(0))+t.maximum(a,b).clamp_max(0)-person[:,4:5]
    body=distance(0,0,.43,.27)
    plus=t.stack([body]+[distance(*r) for r in plan['wheels']]).amin(0)
    body=body.cpu().numpy();plus=plus.cpu().numpy();dev.check()
    assert body.shape==(192,300) and np.all(plus<=body)
    def alarm(row):
        hit=np.flatnonzero(row<.05)
        return 601+int(hit[0]) if len(hit) else None
    data={};error=0.
    for a,k in enumerate(order):
        z=cases[k];f,r,b=z['prediction']
        assert all(p['label']!='excluded' for p in [f,r,b]) and alarm(body[a])==r['alarm']
        error=max(error,abs(r['minimum']-float(min(body[a]))))
        if r['actual']:error=max(error,abs(r['at_event']-float(body[a,r['actual']-601])))
        r_alarm=alarm(plus[a]);both=min((i for i in [f['alarm'],r_alarm] if i),default=None)
        def state(ref,first):
            truth=ref['actual']
            result='censored' if ref['label']=='censored' else ('TP' if first else 'FN') if truth else ('FP' if first else 'TN')
            return dict(before=ref['label'],after=result,alarm=first,actual=truth)
        part=z['snap'][str(z['first'][1])][1]['kind'] if z['first'][1] else 'none'
        data[k]=dict(part=part,minimum=float(min(plus[a])),at_event=float(plus[a,r['actual']-601]) if r['actual'] else None,
                    rear=state(r,r_alarm),either=state(b,both))
    assert error<=1e-8
    by={s+a:profile(data,[k for k in data if k[-3]==s and (a=='*' or k[-1]==a)]) for s in 'OM' for a in '*NLR'}
    mechanical=all(by[s+'*']['rear']['before'].get('FN',0)>by[s+'*']['rear']['after'].get('FN',0)
          and all(by[s+'*'][v]['added']==by[s+'*'][v]['lost']==0 for v in ['rear','either']) for s in 'OM')
    x.write(O/'WHEEL_CASES.json',data)
    x.write(O/'WHEEL_RESULT.json',dict(rows=x.sha(O/'WHEEL_CASES.json'),plan=x.sha(PLAN),summary=by,mechanical=mechanical,
       max_body_error=error,decision_frames=384,forecast_times=57600,resources=dev.summary(),physics=0,policy_queries=0,**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as fd,ExitStack() as stack:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            assert not (O/'STOP').exists()
            if sys.argv[1]=='register':register(x.Guard())
            else:
                assert sys.argv[1]=='main' and not (O/'WHEEL_START.json').exists()
                run(x.Guard(),stack)
        except BaseException:
            x.write(O/f'WHEEL_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
