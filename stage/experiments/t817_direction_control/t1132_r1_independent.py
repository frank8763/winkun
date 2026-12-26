"""CPU-only audit from tick witnesses. No imports from the producer or its selection code."""
import math,gzip,json,fcntl,subprocess,traceback,time,hashlib,statistics
from collections import Counter,defaultdict
from pathlib import Path
import t1091_r1_exporter as x
R=x.RUNS;S=R/'t1131_clearance';O=R/'t1132_pose_error_recovery'
base=dict(physics=0,static_forward=0,policy_queries=0,actor_gate='NO-GO',**x.BASE)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def retired(r):
    p=Path('/proc',str(r['pid']),'stat')
    assert not p.is_file() or int(p.read_text().rsplit(')',1)[1].split()[19])!=r['ticks']
def orientation(q):
    a,b,c,d=q[3:7]
    return math.atan2(2*a*d+2*b*c,1-2*c*c-2*d*d)
def box(u,v,l,w):
    a,b=abs(u)-l,abs(v)-w
    if a>0 and b>0:return math.sqrt(a*a+b*b)
    return max(a,b)
def calculate(p,q,z,c,j):
    dt=(z['step']-600)*.002
    fx=q[0]+(q[0]-p[0])/.2*dt
    fy=q[1]+(q[1]-p[1])/.2*dt
    rot=orientation(q)+math.remainder(orientation(q)-orientation(p),math.tau)*5*dt
    target=z['qpos']
    px,py=[orig+vel*z['step']/500 for orig,vel in zip(c['origin'][j],c['velocity'][j])]
    dx=(px-fx,px-target[0]);dy=(py-fy,py-target[1])
    body=[];f=[]
    for theta in (rot,orientation(target)):
        ux=[a*math.cos(theta) for a in dx];uy=[b*math.sin(theta) for b in dy]
        vx=[-a*math.sin(theta) for a in dx];vy=[b*math.cos(theta) for b in dy]
        for y in range(2):
            for xx in range(2):
                u=ux[xx]+uy[y];v=vx[xx]+vy[y]
                chassis=box(u,v,.43,.27)
                wheel=box(u+.3,abs(v)-.27,.12,.035)
                body.append(chassis-c['radius'][j])
                f.append(min(chassis,wheel)-c['radius'][j])
    def effect(a,b,d):
        return math.fsum([(f[a]-f[0])/3,(f[a+b]-f[b])/6,(f[a+d]-f[d])/6,(f[7]-f[b+d])/3])
    surface=z['surface'][j]
    return dict(x=effect(1,2,4),y=effect(2,1,4),yaw=effect(4,1,2),geom=surface-f[7],
     coalitions=f,pred=f[0],actual=f[7],surface=surface,body_pred=body[0],body_actual=body[7],
     pose_error_m_m_rad=[target[0]-fx,target[1]-fy,orientation(target)-rot])
def stats(data):
    keys=['x','y','yaw','geom'];series={}
    for k in ['pred','actual','surface']+keys:
        v=sorted(z[k] for z in data);n=len(v)
        series[k]=[v[0],(v[n//2]+v[(n-1)//2])/2,v[-1]]
    return dict(n=len(data),series=series,negative=[len([v for v in data if v[k]<0]) for k in keys],
        sufficient=[sum(v['pred']>=.05 and v[k]<.05-v['pred'] for v in data) for k in keys],
        solo=[sum(v['coalitions'][i]<.05<=v['pred'] for v in data) for i in [1,2,4]],
        actual_pose_below=sum(v['coalitions'][-1]<.05 for v in data),baseline_below=sum(v['coalitions'][0]<.05 for v in data))
def audit(g):
    plan=read(O/'READOUT_PLAN.json');result=read(O/'RESULT.json')
    assert result['status']=='COMPLETE' and result['resources']['device']=='cuda' and result['resources']['peak_bytes']>0
    assert result['plan']==sha(O/'READOUT_PLAN.json') and result['cases']==sha(O/'CASES.json') and result['start']==sha(O/'READ_START.json')
    assert plan['pins'][str(Path(__file__).resolve().relative_to(x.ROOT))]==sha(Path(__file__).resolve())
    for f in (result,plan,read(O/'PREFLIGHT.json')):retired(f)
    for k,h in plan['pins'].items():
        g.check();assert sha(x.ROOT/k)==h,k
    assert not any(O.glob('*ERROR*')) and not any(O.glob('*FAIL*'))
    x.write(O/'AUDIT_START.json',dict(result=sha(O/'RESULT.json'),cases=sha(O/'CASES.json'),plan=sha(O/'READOUT_PLAN.json'),**base,**x.identity()))
    a=read(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    ids=[i for i,v in enumerate(a['geom_bodyid']) if v]
    assert a['vehicle_geom_size'][ids.index(23)][:2]==[.43,.27]
    for idx,sign in [(29,1),(31,-1)]:
        assert a['body_pos'][a['geom_bodyid'][idx]][:2]==[-.3,sign*.27]
        assert a['vehicle_geom_size'][ids.index(idx)][:2]==[.12,.035]
    cards=read(R/'t1130_turn/REGISTRATION.json')['cards'];cases=read(S/'CASES.json');wheels=read(S/'WHEEL_CASES.json')
    src=read(S/'REGISTRATION.json')['paths'];got=read(O/'CASES.json');pre=read(O/'PREFLIGHT.json')
    delta=[];closure=[];ref=[];clock=[];out={};lines=0;profiles=defaultdict(list)
    def compare(a,b):
        assert type(a)==type(b),(type(a),type(b))
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:compare(a[k],b[k])
        elif isinstance(a,list):
            assert len(a)==len(b)
            for s,t in zip(a,b):compare(s,t)
        elif isinstance(a,float):
            assert math.isfinite(a) and math.isfinite(b)
            delta.append(abs(a-b))
        else:assert a==b,(a,b)
    assert len(src)==len(cases)==192 and set(src)==set(cases)==set(wheels)
    for k,filename in sorted(src.items()):
        g.check();assert not (O/'STOP').exists() and not (R/'t1132_pose_error/STOP').exists()
        name,arm=k.split(':');c=cards[name];case=cases[k];pred=case['prediction']
        assert c['split']=='TRAIN' and arm in 'NLR'
        assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+c['layout']).encode()).hexdigest(),16)%100<60
        path=x.ROOT/filename
        with path.with_name('decisions.jsonl').open('rb') as f:
            hist={d['k']:d['frame'] for d in (json.loads(next(f)) for _ in range(7)) if d['k'] in (5,6)}
        stop=min(case['steps'],900);history={};events=[None,None];targets={}
        # Derive comparable targets from the first breach in the raw stream, not the preflight table.
        with gzip.open(path,'rt') as f:
            for step in range(1,stop+1):
                raw=next(f);lines+=1
                if step<500 or 500<step<600:continue
                z=json.loads(raw)
                assert step==z['step'];clock.append(abs(z['time']-step/500))
                if step in (500,600):
                    history[step]=z['qpos'];d=hist[step//100]
                    assert d['qpos']==history[step] and d['step']==step
                    clock.append(abs(d['time']-step/500));continue
                for j in range(2):
                    if z['gap'][j]<.05 and events[j] is None:
                        events[j]=step;targets[j]=z
                    if not events[j] and (step==pred[j]['alarm'] or (step==900 and j not in targets)):targets[j]=z
        joint=min((t for t in events if t),default=None)
        alarms=[pred[j]['alarm'] for j in (0,1)]
        both=min((t for t in alarms if t),default=None)
        def label(hit,alarm):
            if hit:return 'TP' if alarm else 'FN'
            return 'censored' if stop<900 else 'FP' if alarm else 'TN'
        together=label(joint,both)
        assert (joint,both,together)==(pred[2]['actual'],pred[2]['alarm'],pred[2]['label'])
        if together=='FN':assert joint==events[1]
        for j in range(2):
            key=f'{k}:{j}';e=events[j];t=targets.get(j);alarm=alarms[j];lab=label(e,alarm)
            assert e==pred[j]['actual'] and lab==pred[j]['label']
            target=t['step'] if t else None
            kind='excluded' if not t else 'event' if e else 'alarm' if alarm else 'horizon'
            assert pre['slots'][key]==[kind,target,lab]
            part=None;val=None
            if t:
                val=calculate(history[500],history[600],t,c,j)
                closure.append(abs(math.fsum(val[v] for v in ['pred','x','y','yaw','geom'])-val['surface']))
                if e:
                    snap=case['snap'][str(e)][j];part=snap['kind']
                    assert snap['contact']==False and val['surface']<.05
                    ref.extend([abs(snap['distance']-val['surface']),abs(pred[j]['at_event']-val['body_pred'])])
                    if j:ref.append(abs(wheels[k]['at_event']-val['pred']))
                if kind=='alarm':assert val['body_pred']<.05
                if kind=='horizon':assert val['body_pred']>=.05
                person=['front','rear'][j]
                profiles[person].append(val);profiles[person+'_'+lab].append(val)
                if j:
                    tags=[name[-1],arm,name[-1]+arm,c['group']]
                    for tag in tags:profiles['rear/'+tag].append(val)
                    if lab=='FN':
                        for tag in tags:profiles['miss/'+tag].append(val)
                        profiles['joint_FN' if together=='FN' else 'masked_FN'].append(val)
                    else:profiles['rear_other'].append(val)
            out[key]=dict(person=j,layout=c['layout'],arm=arm,side=name[-1],group=c['group'],label=lab,joint=together,
               kind=kind,target=target,alarm=alarm,first=case['first'][j],nearest=part,values=val)
    compare(out,got)
    sums={s:stats(v) for s,v in profiles.items()};compare(sums,result['profiles'])
    counts={str(j):dict(Counter(r['kind'] for r in out.values() if r['person']==j)) for j in (0,1)}
    assert counts==result['counts']==pre['counts']
    assert len(out)==384 and len(closure)==340 and lines<=192*900
    assert max(clock)<=1e-10 and max(max(delta),max(closure),max(ref))<=1e-8
    fn=profiles['rear_FN'];assert len(fn)==19 and len(profiles['joint_FN'])==9
    gate=[k for k in ['x','y','yaw'] if all(v['pred']>=.05 and v[k]<0 and v['pred']+v[k]<.05 for v in fn)]
    assert gate==result['eligible_motion_terms'] and result['pose_gate']==('PASS' if gate else 'FAIL')
    assert all(result[k]==base[k] for k in base)
    assert result['pose_vectors_upper']==4*len(closure)<=1536 and result['subset_values']==len(closure)*8==2720
    assert result['cases']==sha(O/'CASES.json') and sha(O/'RESULT.json')==read(O/'AUDIT_START.json')['result']
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECONSTRUCTION',method='tick stream, scalar projection, weighted subsets',
        plan=sha(O/'READOUT_PLAN.json'),result=sha(O/'RESULT.json'),cases=sha(O/'CASES.json'),start=sha(O/'AUDIT_START.json'),
        counts=counts,tracks=len(src),slots=len(out),lines=lines,comparable=len(closure),float_checks=len(delta),
        max_numeric=max(delta),max_closure_m=max(closure),max_reference_m=max(ref),max_time_s=max(clock),profile_groups=len(sums),
        rear_fn=sums['rear_FN'],joint_fn=sums['joint_FN'],eligible_motion_terms=gate,pose_gate=result['pose_gate'],
        pose_vectors_upper=4*len(closure),subset_values=8*len(closure),resources=g.stats(),**x.identity(),**base))
    print('PASS',len(delta),max(delta),max(closure),max(ref),gate)
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        assert not (O/'AUDIT_START.json').exists()
        try:audit(x.Guard())
        except BaseException:
            x.write(O/f'AUDIT_ERROR_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**base))
            raise
