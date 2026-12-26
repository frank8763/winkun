"""Independent CPU reference. Exact signed gaps, angular ray construction, no model imports."""
import math,struct
from fractions import Fraction as Q
import numpy as np
from t1157_io import O,x,run,check,get,write,retired,digest,BASE

def read(k):
    with np.load(O/(k+'.npz'),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def single(x):return struct.unpack('f',struct.pack('f',x))[0]
def reference(g,spec):
    angles=[single((i/47-.5)*math.pi*1.5) for i in range(48)]
    pkt=np.zeros((36,6,120));pkt[:,:,:48]=1
    ref=np.zeros((36,2,5));p=np.zeros((36,2,2,300));a=p.copy()
    future=np.zeros((36,2,300,2));initial=np.zeros((36,2));caps=[]
    alarms=[];labels=[];times=[];cases=[]
    def first(values,fn,limit=300):
        return next((i for i,w in enumerate(values,1) if i<=limit and fn(w)),0)
    for k,(name,F,R,S,cap,blind) in enumerate(spec):
        check(g)
        for rev in range(2):
            m=1-2*rev;i=2*k+rev;caps.append(cap);pkt[i,:,54]=m/4
            rows=[];contacts=[];violations=[];initial_bad=[]
            for r in [0,1]:
                q=2*r-1;side=m*q;h=[F,R][r];goal=[F,S][r];xmm=300-500*r
                speed=Q(1,2) if h else -Q(1,25)
                D=Q(2*h-1-2*q,4) if h else Q(481,4)
                initial[i,r]=float(D);initial_bad.append(D<50)
                true_speed=(D+Q(q,2))/Q(2*goal-1,2) if goal else speed
                absent=blind==r+1
                if not absent:ref[i,r]=[1,xmm/1000,float(side*(525+D)/1000),0,float(Q(m,4)-side*speed/2)]
                for t in range(6):
                    if absent and t!=5:continue
                    centre=complex(xmm-480,side*float(525+D+(5-t)*100*speed))
                    L=abs(centre);angle=math.atan2(centre.imag,centre.real);alpha=math.asin(220/L)
                    for j,direction in enumerate(angles):
                        d=math.remainder(direction-angle,math.tau)
                        if abs(d)>alpha:continue
                        root=L*(math.cos(d)-math.sqrt((220/L)**2-math.sin(d)**2))
                        pkt[i,t,j]=min(pkt[i,t,j],single(root/6000))
                predicted=[D-speed*j for j in range(1,301)]
                real=[D-true_speed*j for j in range(1,301)]
                # x lies inside a wheel strip and even the extended analytic continuation stays outside y=305.
                assert min(min(predicted),min(real))>-219 and 180<=abs(xmm)<=420
                bias=Q(q,2)
                pre=[z+bias for z in predicted];truth=[z+bias for z in real]
                assert first(pre,lambda z:z<=0)==(h if h<=300 else 0)
                assert first(truth,lambda z:z<=0)==(goal if goal<=300 else 0)
                a[i,r]=[truth,real]
                future[i,r,:,0]=xmm/1000
                future[i,r,:,1]=[float((Q(j*m,2)+side*(525+y))/1000) for j,y in enumerate(real,1)]
                contacts.append(first(truth,lambda z:z<=0,cap))
                violations.append(first(real,lambda z:z<50,cap))
                if absent:rows.append([-1,-1,-1])
                else:
                    p[i,r]=[pre,predicted]
                    rows.append([first(pre,lambda z:z<=0),first(predicted,lambda z:z<50),first(predicted,lambda z:z<=0)])
            alarms.append(rows)
            hits=[(j,r+1) for r,j in enumerate(contacts) if j]
            end,event=min(hits) if hits else (cap,0 if cap==300 else 3)
            markers=[];codes=[];errors=[]
            for r in range(2):
                j=violations[r]
                markers.append(-1 if initial_bad[r] else j if 0<j<=end else 0 if end==300 else -2 if not hits else -3)
                z=rows[r][0]
                codes.append(-3 if r+1!=event else -2 if z<0 else -1 if not z else 0 if z>end else 1 if end-z>1 else 2)
                errors.append(z-end if r+1==event and z>0 else None)
            safe=int(event==0 and markers==[0,0])
            labels.append([end,event,*markers,safe]);times.append(codes)
            case=dict(name=name,mirror=m,alarm=rows,visible_steps=end,event=event,first_below50=markers,
                      safe=bool(safe),timing=codes,delay_steps=errors)
            cases.append(case)
    inputs=dict(history=pkt,clock=np.array([[-500,-400,-300,-200,-100,0]]*36))
    future_data=dict(world=future,cap=np.array(caps),initial_mm=initial)
    prediction=dict(tracks=ref,gaps=p,alarms=np.array(alarms))
    scored=dict(outcome=np.array(labels),timing=np.array(times),actual=a)
    return dict(OBS=inputs,FUTURE=future_data,FORECAST=prediction,SCORED=scored),cases

def audit(g,stack):
    assert not (O/'AUDIT_START.json').exists()
    pid=retired(get('START'));inp=get('INPUTS');retired(inp)
    marks=dict(reg=digest('REGISTRATION'),result=digest('RESULT'),inputs=digest('INPUTS'),frozen=digest('FROZEN'))
    write('AUDIT_START',dict(primary_retired=pid,**marks,**x.identity(),**BASE))
    expected,cases=reference(g,get('REGISTRATION')['spec'])
    check(g)
    res=get('RESULT');frozen=get('FROZEN')
    assert retired(res)==retired(frozen)==pid and res['frozen']==marks['frozen']
    assert res['start']==frozen['start']==digest('START') and get('START')['inputs']==marks['inputs']
    assert res['reg']==inp['reg']==marks['reg'] and frozen['prediction']==res['prediction']
    assert frozen['rejected']==['real','old','split','dt','path','sha']
    assert res['resources']['gpu'] and res['gpu_checks']==4 and res['peak_bytes']>0
    assert inp['obs']==dict(producer='T1157',schema='synthetic-crossing-v1',partition='SYNTHETIC_ONLY',
        clock_us=2000,observation='OBS.npz',sha256=x.sha(O/'OBS.npz'))
    errors={};counts={};data={}
    for group,h in [('OBS',inp['obs']['sha256']),('FUTURE',inp['future']),('FORECAST',res['prediction']),('SCORED',res['scored'])]:
        check(g);assert x.sha(O/(group+'.npz'))==h
        values=read(group);data.update(values)
        assert set(values)==set(expected[group])
        for key,ref in expected[group].items():
            u=values[key];assert u.shape==ref.shape and np.isfinite(u).all(),key
            counts[key]=int(u.size)
            if key in ['clock','cap','alarms','timing','outcome']:assert np.array_equal(u,ref),(key,u,ref)
            else:
                if key=='tracks':assert np.array_equal(u[:,:,0],ref[:,:,0])
                if key=='history':assert np.array_equal(u[:,:,48:],ref[:,:,48:])
                errors[key]=float(abs(u-ref).max())
                limit=dict(history=1e-7,tracks=1e-5,gaps=.01,actual=1e-8,world=1e-11,initial_mm=1e-11)[key]
                assert errors[key]<=limit,(key,errors[key],limit)
    check(g)
    for b in (0,1):
        by={c['name']:c for c in cases[b::2]}
        for key,delay in [('late1',1),('late100',100),('early',-100)]:
            assert by[key]['delay_steps'][1]==delay
        assert by['R299']['event']==2 and by['slow']['safe'] and by['separate']['safe']
        assert by['race']['event']==2 and by['swap']['event']==1 and by['short']['event']==3
        assert by['short']['first_below50']==[-2,-2] and by['R299']['first_below50'][0]==-3
        assert by['F1']['first_below50'][0]==by['R2']['first_below50'][1]==-1
        for r,who in enumerate(['F','R']):
            assert by[who+'missing']['timing'][r]==-2 and not by[who+'missing']['safe']
            for target in [299,300,301]:
                c=by[who+str(target)]
                assert c['alarm'][r][0]==(target if target<301 else 0)
                assert c['alarm'][r][1]>0 and (target>300 or c['alarm'][r][2]!=target)
        indices={c['name']:2*k+b for k,c in enumerate(cases[b::2])}
        for left,right in [('R299','late1'),('R299','late100'),('R299','slow'),('race','swap')]:
            i,j=indices[left],indices[right]
            for key in ['history','clock','tracks','alarms','gaps']:assert np.array_equal(data[key][i],data[key][j]),key
            assert not np.array_equal(data['outcome'][i],data['outcome'][j])
    for key in ['alarms','outcome','timing']:assert np.array_equal(data[key][::2],data[key][1::2])
    counts_by=lambda fn:[sum(int(fn(c,r)) for c in cases) for r in range(2)]
    summary=dict(labels=[sum(c['event']==k for c in cases) for k in range(4)],
        eligible=counts_by(lambda c,r:c['alarm'][r][0]>=0),predicted_contact=counts_by(lambda c,r:c['alarm'][r][0]>0),
        predicted_breach=counts_by(lambda c,r:c['alarm'][r][1]>0),safe=sum(c['safe'] for c in cases),
        timing=[sum(c['timing'].count(i) for c in cases) for i in (-3,-2,-1,0,1,2)],
        wrong_clock_changes=counts_by(lambda c,r:c['alarm'][r][0]!=c['alarm'][r][2]))
    assert summary==res['summary'] and min(summary['wrong_clock_changes'])>0
    write('CASES',dict(rows=cases,reg=marks['reg'],**x.identity(),**BASE))
    write('INDEPENDENT',dict(status='PASS_ANALYTIC_SYNTHETIC_ONLY',start=digest('AUDIT_START'),cases=digest('CASES'),
        max_abs=errors,compared=counts,summary=summary,identical_history_pairs=8,**marks,resources=g.stats(),**x.identity(),**BASE))
    print('independent',summary,errors,counts)
if __name__=='__main__':run(audit)
