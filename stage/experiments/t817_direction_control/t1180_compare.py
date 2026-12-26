from t1178_control import *
import numpy as np,math
A=R/'t1178_ego'
B=R/'t1179_ego_score'
D0=R/'t1175_progress'
Y=R/'t1177_rear_projection'
def sign(v):return int(v>1.e-10)-int(v< -1.e-10)
from t1165_compare import match
def run():
    out=start('RESULT')
    a,b=[load(out/(r+'.json')) for r in ['INDEPENDENT','MAIN']]
    assert not a['read_main'] and a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=dict(numeric=0,exact=0,max_error=0.,independent=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'))
    f=b['findings'];match(a['findings'],f,stat)
    pairs,inter,arms=[f[k] for k in ('pairs','inter','arms')]
    def metrics(rows):
        v=np.array(rows);e=v[:,6:]
        assert np.max(abs(e.sum(1)+v[:,0]-v[:,1]))<=1.e-9
        winners=np.bincount(np.argmax(abs(e),axis=1),minlength=3)
        def correct(i,j):return sum(sign(row[i])*sign(row[j])>0 for row in rows)
        return dict(n=len(rows),mae=abs(e).mean(0).tolist(),rmse=np.sqrt((e**2).mean(0)).tolist(),
                    largest=winners.tolist(),H_correct=correct(2,3),C_correct=correct(4,5),
                    reinforce=sum(sign(x)*sign(y)>0 for x,y,z in e.tolist()),
                    cancel=sum(sign(x)*sign(y)<0 for x,y,z in e.tolist()))
    def ok(v):return sign(v[0])*sign(v[1])>0
    flips=[];false=[];fail=[]
    for group in inter:
        lo,hi=[pairs[group+':'+i] for i in ('01','23')]
        if sign(lo[0])!=sign(hi[0]):
            flips.append(group)
            if not (ok(lo) and ok(hi)):fail.append(group)
        elif sign(lo[1])*sign(hi[1])<0:false.append(group)
    assert [len(flips),len(false),len(fail)]==[23,15,17]
    no=[k for k,z in pairs.items() if not ok(z)];assert len(no)==47
    q=dict(all=metrics(list(pairs.values())),wrong=metrics([pairs[k] for k in no]),
           correct=metrics([z for z in pairs.values() if ok(z)]),all_interactions=metrics(list(inter.values())),
           reversal=metrics([inter[k] for k in flips]),failed_reversal=metrics([inter[k] for k in fail]),
           false_reversal=metrics([inter[k] for k in false]))
    motion={}
    for k in ['5','6']:
        rows=[v[1][k] for v in arms.values()]
        pick=[r for r in rows if r[0]>100]
        u,v=[np.array([row[i] for row in pick]) for i in (1,2)]
        motion[k]=dict(n=len(pick),at100=sum(j[0]==100 for j in rows),before100=sum(j[0]<100 for j in rows),
            mean100=u.mean(0).tolist(),meanpre=v.mean(0).tolist(),increased=(v>u).sum(0).tolist(),
            max100=u.max(0).tolist(),positive100=(u>1.e-9).sum(0).tolist())
    tails={n:v for n,v in arms.items() if v[3]=='rear' and v[1]['6'][0]==300}
    failed={n:v for n,v in arms.items() if v[4]!=(v[1]['6'][0] if v[3]=='rear' else 0)}
    assert len(tails)==5 and len(failed)==13
    assert all(abs(p-z-err-dy)<1e-9 for _,_,(p,y,z,err,dy),_,_ in arms.values())
    finish(out,'RESULT','PHASE_ERRORS_AUDITED_NO_GO',comparison=stat,physics=0,policy_queries=0,
        max_handoff=max(v[0] for v in arms.values()),motion=motion,segments=q,tail=tails,failed_rear=failed,
        wrong=no,failed_reversal=fail,false_reversal=false,original_models_unchanged=True,
        development_decoded=0,training_authorized=False,direction='UNRESOLVED',posthoc_only=True)
if __name__=='__main__':run()
