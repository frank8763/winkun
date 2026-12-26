from t1203_register import *
import math
def view():
    z=load(U/'COLD_EVAL.json')['data']['grid']
    rows={}
    for k,(ids,a,mu,sd,p,cl,logit,g) in z.items():
        rows[k]=[ids[0],a,[logit,-mu[1],-g[1],g[1]-mu[1]]]
    assert len(rows)==2052
    return rows
def audit(out):
    assert load(out/'CHECK.json')['status']=='VIEW_SEALED'
    pr=load(out/'COLD_VIEW.json')['findings']
    y=load(G/'INDEPENDENT.json')['findings']['rows']
    assert y.keys()==pr.keys() and all(pr[k][:2]==v[:2] for k,v in y.items())
    pos=[];neg=[]
    for k,v in y.items():
        if v[2]==300:
            assert v[3] in ('rear','none')
            (pos if v[3]=='rear' else neg).append(k)
    assert (len(pos),len(neg))==(5,775)
    rows={}
    for a in pos:
        for b in neg:
            delta=[s-t for s,t in zip(pr[a][2],pr[b][2],strict=True)]
            assert abs(delta[1]-delta[2]-delta[3])<=1e-9
            flags=[v<=0 for v in delta]
            flags.extend([flags[0] and flags[2],flags[1] and flags[2],all(flags)])
            group=('persistent' if flags[1] else 'fixed') if flags[2] else ('new' if flags[1] else 'kept')
            rows[a+'|'+b]=[delta,flags,group,a.partition('-B')[0]==b.partition('-B')[0]]
    return rows
if __name__=='__main__':
    role=os.environ['STAGE_ROLE'];out=start(role)
    finish(out,role,'COLD',findings=view() if role=='COLD_VIEW' else audit(out))
