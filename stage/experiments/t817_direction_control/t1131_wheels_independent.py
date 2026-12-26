"""T1131 wheel audit. Scalar rectangle projection at each step from two saved poses."""
import fcntl,math,time,traceback,json
from collections import Counter
from pathlib import Path
import t1091_r1_exporter as x
O=x.RUNS/'t1131_clearance';T=x.RUNS/'t1130_turn'
def position(v):
    q=v['frame']['qpos'];a,b,c,d=q[3:7]
    assert v['frame']['step']==v['k']*100 and abs(v['frame']['time']-v['k']/5)<1e-10
    return q[0],q[1],math.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
def dist(u,v,s,t):
    dx=abs(u)-s;dy=abs(v)-t
    if dx<0 and dy<0:return max(dx,dy)
    return math.sqrt(max(0.,dx)**2+max(0.,dy)**2)
def forecast(p,q,c):
    vx=(q[0]-p[0])/.2;vy=(q[1]-p[1])/.2;w=math.remainder(q[2]-p[2],math.tau)/.2
    body=[];extra=[]
    for j in range(601,901):
        dt=(j-600)/500;theta=q[2]+dt*w
        px=c['origin'][1][0]+c['velocity'][1][0]*(j/500)
        py=c['origin'][1][1]+c['velocity'][1][1]*(j/500)
        x1=px-q[0]-dt*vx;y1=py-q[1]-dt*vy
        u=x1*math.cos(theta)+y1*math.sin(theta)
        v=y1*math.cos(theta)-x1*math.sin(theta)
        h=dist(u,v,.43,.27)-c['radius'][1]
        tire=dist(u+.30,abs(v)-.27,.12,.035)-c['radius'][1]
        body.append(h);extra.append(min(h,tire))
    return body,extra
def run(g):
    load=lambda name:x.read(O/('WHEEL_'+name+'.json'))
    plan=load('PLAN');res=load('RESULT')
    assert x.sha(O/'WHEEL_PLAN.json')==res['plan'] and res['rows']==x.sha(O/'WHEEL_CASES.json')
    path=Path('/proc',str(res['pid']),'stat')
    assert not path.exists() or int(path.read_text().rsplit(')',1)[1].split()[19])!=res['ticks']
    for k,h in plan['pins'].items():
        g.check();assert x.sha(x.ROOT/k)==h,k
    x.write(O/'WHEEL_AUDIT_START.json',dict(result=x.sha(O/'WHEEL_RESULT.json'),**x.identity(),**x.BASE))
    c=x.read(x.RUNS/'t1128_factory/ASSEMBLY_CONTRACT.json')
    geom=[j for j,b in enumerate(c['geom_bodyid']) if b]
    for j,s in [(29,1),(31,-1)]:
        i=c['geom_bodyid'][j];idx=geom.index(j)
        assert c['body_pos'][i]==[-.30,.27*s,-.12] and c['vehicle_geom_size'][idx][:2]==[.12,.035]
        assert c['body_parentid'][i]==c['geom_bodyid'][23] and c['vehicle_geom_pos'][idx]==[0,0,0]
    cards=x.read(T/'REGISTRATION.json')['cards']
    cases=x.read(O/'CASES.json');got=load('CASES');err=0.;rows={}
    for k,path in plan['paths'].items():
        g.check()
        with (x.ROOT/path).open('rb') as stream:
            for j in range(7):
                line=next(stream)
                if j==5:p=position(json.loads(line))
                if j==6:q=position(json.loads(line))
        z=cases[k];ref=got[k]
        body,expanded=forecast(p,q,cards[k.split(':')[0]])
        rear=z['prediction'][1];actual=rear['actual']
        first=lambda arr:next((j for j,d in enumerate(arr,601) if d<.05),None)
        assert first(body)==rear['alarm']
        err=max(err,abs(min(body)-rear['minimum']),abs(min(expanded)-ref['minimum']))
        if actual:err=max(err,abs(rear['at_event']-body[actual-601]),abs(ref['at_event']-expanded[actual-601]))
        else:assert ref['at_event']==None
        r=first(expanded);f=z['prediction'][0]['alarm'];joint=min(f,r) if f and r else f or r
        part=z['snap'][str(z['first'][1])][1]['kind'] if z['first'][1]!=None else 'none'
        assert part==ref['part']
        rows[k]=dict(part=part)
        for mode,j,pred in [('rear',1,r),('either',2,joint)]:
            step=z['first'][1] if j==1 else min((v for v in z['first'] if v),default=None)
            event=step if step and step<=900 else None
            label=('TP' if event else 'FP') if pred else ('FN' if event else 'TN')
            if z['steps']<900 and not event:label='censored'
            prior=z['prediction'][j]['label']
            assert ref[mode]==dict(before=prior,after=label,actual=event,alarm=pred)
            rows[k][mode]=(prior,label,event)
    assert set(rows)==set(got)==set(cases) and len(got)==192 and err<=1e-8
    groups={};valid=True
    for side in ['M','O']:
        for a in ['N','L','R','*']:
            sub=[v for k,v in rows.items() if k.split(':')[0].endswith('_'+side) and (a=='*' or k.endswith(':'+a))]
            z=groups[side+a]=dict(n=len(sub))
            for mode in ['rear','either']:
                old=Counter();new=Counter();gains=Counter();lead=loss=extra=0
                for case in sub:
                    pre,now,step=case[mode]
                    old[pre]+=1;new[now]+=1
                    lead+=int(now=='TP' and step-600>=100)
                    loss+=int(pre=='TP' and now!='TP')
                    extra+=int(now=='FP' and pre!='FP')
                    if pre=='FN' and now=='TP':gains[case['part']]+=1
                z[mode]=dict(before=dict(old),after=dict(new),corrected=dict(gains),lead100=lead,added=extra,lost=loss)
                if a=='*' and (loss or extra or (mode=='rear' and old['FN']<=new['FN'])):valid=False
    assert groups==res['summary'] and valid==res['mechanical']
    assert x.sha(O/'WHEEL_RESULT.json')==load('AUDIT_START')['result'] and res['rows']==x.sha(O/'WHEEL_CASES.json')
    x.write(O/'WHEEL_INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',mechanical=valid,rows=res['rows'],forecast_times=57600,
       result=load('AUDIT_START')['result'],start=x.sha(O/'WHEEL_AUDIT_START.json'),max_error=err,decision_frames=384,
       summary=groups,resources=g.stats(),physics=0,policy_queries=0,**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run(x.Guard())
        except BaseException:
            x.write(O/f'WHEEL_AUDIT_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
