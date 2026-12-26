"""Independent projection at the pre-integration vehicle pose, paired to the current person."""
from t1168_io import *
import math,cmath,numpy as np,gzip
from t1134_independent import geometry,synthetic
P=R/'t1176_goal_frame'
def posefile(p):
    q=[]
    with gzip.open(p,'rb') as fh:
        for i,line in enumerate(fh,1):
            if i<600:continue
            z=json.loads(line)
            assert z['step']==i
            q.append(z['qpos'])
    return np.array(q[:-1]),z['contact']

def estimate(x,v):
    w,a,b,c=x[0,3:7]
    aim=cmath.exp(1j*math.atan2(2*(w*c+a*b),1-2*(b*b+c*c)))
    u=complex(*x[0,:2])+aim*complex(*v[:2])
    d=aim*complex(*v[2:])/500
    return np.array([[(u+j*d).real,(u+j*d).imag] for j in range(1,len(x)+1)])
def project(names,series,points,model):
    output={}
    for i in range(0,len(names),32):
        health()
        batch=names[i:i+32]
        q=np.concatenate([series[n] for n in batch])
        z=np.concatenate([points[n] for n in batch])
        dist=geometry(q,z,.22,model)[:,-3:]
        idx=0
        for n in batch:
            step=len(series[n])
            output[n]=dist[idx:idx+step]
            idx+=step
        assert idx==len(dist)
    return output
def describe(v,hit=None):
    m=v.min(1)
    j=next((i for i,d in enumerate(m,1) if d<=0),0)
    piece=(23,29,31)[int(np.argmin(v[-1]))]
    row=[j,float(min(m)),float(m[-1]),piece]
    if hit is not None:
        neg=m[:-1] if hit else m
        row+=[float(min(neg)),float(m[-2]),sum(1 for x in neg if x<=0),bool(m[-1]<=0)]
    return row
def run():
    out=start('INDEPENDENT')
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    assert synthetic(model)==4
    frozen=load(P/'COLD_FORECAST.json')
    paths={p.parent.name:p for p in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    refs={d[0] for d in frozen.values()}
    assert len(refs)==352 and paths.keys()==frozen.keys()
    names=sorted(paths)
    cars={};ends={}
    for j,n in enumerate(sorted(refs)):
        if j%24==0:health()
        cars[n],ends[n]=posefile(paths[n])
        assert len(cars[n])==300 and '-V0-' in n
    table={};people={}
    for n,(ref,m,_) in frozen.items():
        assert ref.split('-V')[0]!=n.split('-V')[0] and ref.split('-B')[1]==n.split('-B')[1]
        table[n]=cars[ref]
        people[n]=estimate(table[n],m[1])
    first=project(names,table,people,model)
    pred={n:describe(first[n]) for n in names}
    dst=out/'COLD_REAR.json';ctl.put(dst,pred);seal=sha(dst)
    cards=load(C/'REGISTRATION.json')['cards']
    old=load(P/'INDEPENDENT.json')['findings']['events']
    truth={};meas={}
    for j,n in enumerate(names):
        if j%24==0:health()
        if n not in cars:cars[n],ends[n]=posefile(paths[n])
        k=n.rsplit('-B',1)[0]
        a=cards[k]
        assert a['split']=='TRAIN'
        truth[n]=np.array([[x+v*(600+i)/500 for x,v in zip(a['origin'][1],a['velocity'][1])] for i in range(1,len(cars[n])+1)])
        meas[n]=estimate(cars[n],frozen[n][1][1])
    y=project(names,cars,meas,model)
    z=project(names,cars,truth,model)
    result={}
    for n in names:
        count=len(cars[n]);label=old[n][1]
        assert count==old[n][0] and ends[n]=={'none':[],'rear':['real_circle_obs_1'],'front':['real_circle_obs_0']}[label]
        result[n]=[count,label,*[describe(value,label=='rear') for value in [first[n][:count],y[n],z[n]]]]
    total=sum(map(len,cars.values()))
    assert total==139608 and sha(dst)==seal
    finish(out,'INDEPENDENT','INDEPENDENT_POLAR_REAR',read_main=False,forecast=seal,
           findings=dict(pred=pred,rows=result,observed=total,synthetic=4))
if __name__=='__main__':run()
