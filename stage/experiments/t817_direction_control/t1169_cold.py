"""Second representation and scalar evaluation of frozen T1098/T1099 parameters."""
import math,itertools,numpy as np
from collections import defaultdict
from t1168_io import *
import t1098_independent as ind
from t1098_precheck import cold_features
from t1091_r1_cold import hash_obj
def qval(m,r):
    f=r['feature']
    d,s=r['action_normalized']
    u=(1+d)**2*.25
    a=[u,s,s*s,u*s,u*s*s,d,d*d*s*s]
    h=.8
    for t in range(20,81):
        if min(ind.gap(r,t/100,k) for k in (4,10))<0:
            h=t/100
            break
    def bound(x):return min(.5,max(-.5,x))
    c=[1,3*(h-.8),7*(h-.8)**2,f[8]/4,bound(4*(f[13]-.235)),bound(4*f[17]),bound(60*(f[18]-.064))]
    basis=a+[s**3,s**4,d*s,d*d,d*s**3]
    for x in (.12,.34,.55,.72):
        for y in (-.9,-.55,-.25,0,.25,.55,.9):
            basis.append(math.exp(-.5*(((d-x)/.155)**2+((s-y)/.23)**2)))
    z=[x*y for x in c for y in basis]
    b=[1,f[8],f[4],f[10],f[7],f[13],f[17],f[18],*a,*[w*f[8] for w in a]]
    raw=[ind.gap(r,.8,k) for k in (4,10)]
    corrected=[g+math.fsum(x*y for x,y in zip(b,w,strict=True)) for g,w in zip(raw,m['corr'],strict=True)]
    def loss(mm):return 12/(1+math.exp(min(60,max(-60,min(mm)*5))))
    effect=math.fsum((x-v)*sum(w[1:]) for x,v,w in zip(z,m['center'],m['beta'],strict=True))
    base=ind.value(r,m['base'])[1]
    return [float(base+effect-loss(corrected)+loss(raw)),float(base)]
def run():
    out=start('INDEPENDENT')
    ref=load(R/'t1168_real_support/INDEPENDENT.json')['findings']['rows']
    m=load(R/'t1098_readout/risk/MODEL.json')
    q=load(R/'t1099_value_r2/model4.json')
    predictions={}
    strata=defaultdict(dict)
    for i,ep in enumerate(sorted((C/'physical').glob('slot*/T1097*-B*'))):
        if i%100==0:health()
        frames=[]
        for k,line in enumerate((ep/'decisions.jsonl').read_text().splitlines()):
            obj=json.loads(line)
            assert k==obj['k'] and obj['frame']['step']==k*100 and abs(obj['frame']['time']-.2*k)<1.e-10
            frames.append(obj['frame']['packet'])
            if k<5:continue
            name=ep.name+':'+str(k)
            hist=frames[-6:]
            h,a,n,event,actual,*_=ref[name]
            assert h==hash_obj(hist)==obj['observation_hash'] and obj['action_hash']==hash_obj(a) and obj['command']['a']==a
            f=list(map(float,cold_features(hist)))
            r=dict(feature=f,action_normalized=a)
            mu,sd,prob,base,_=ind.risk(r,m)
            lo=mu-2.161338027648744*sd
            cls=0 if 1-prob[0]<.5 else 2 if prob[2]>prob[1] else 1
            price=qval(q,r) if k==5 else []
            predictions[name]=[f,mu.tolist(),sd.tolist(),prob.tolist(),base.tolist(),cls,bool(min(lo)>=50),
                               bool(all(z>=p for z,p in zip(actual,lo))),price]
            if k==5:
                start_id,idx=ep.name.split('-B')
                x,y=divmod(int(idx)-1000,22)
                strata[start_id+':'+str(11*(x//2)+y//2)][2*(x%2)+y%2]=(ref[name][5],price[0])
    pairs={}
    def direction(x):return int(x>1e-10)-int(x< -1e-10)
    for key,values in strata.items():
        for i,j in itertools.combinations(range(4),2):
            pairs[key+':'+str(i)+str(j)]=[direction(b-a) for a,b in zip(values[i],values[j])]
    assert set(predictions)==set(ref)
    finish(out,'INDEPENDENT','COLD_TRANSFER_ONLY',read_main=False,findings=dict(pred=predictions,pairs=pairs))
if __name__=='__main__':run()
