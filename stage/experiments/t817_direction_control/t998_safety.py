"""T998. Locked direction-conditional gates, including weak effects for safety flips."""
import math
import numpy as np
from t998_memory import ARMS, TIE, EDGES

def _arrays(rows, coverage, p):
    cost=np.asarray([r['cost'] for r in rows])
    safe=np.asarray([r['safe'] for r in rows],dtype=bool)
    valid=np.asarray([r['prefix_min']>=.05 for r in rows])
    truth=cost[:,0]-cost[:,1]
    def contrast(z):
        values=z.reshape(-1,4)[:,np.asarray(EDGES)]
        return ((values[:,:,1]-values[:,:,0])/2).ravel()[coverage['reverse_edges']]
    result={}
    for name,v in zip(ARMS,np.asarray(p),strict=True):
        summary={}
        for sign,label,idx in [(-1,'low',0),(1,'high',1)]:
            targets={'valid':valid & (truth*sign>=.01),'flip':safe[:,idx]&~safe[:,1-idx]}
            for kind,mask in targets.items():
                right=np.flatnonzero(mask & (v*sign>TIE))
                ids=np.flatnonzero(mask)
                summary[kind+'_'+label]=dict(ids=ids.tolist(),hits=right.tolist(),
                    n=len(ids),correct=len(right),layouts=len(np.unique(ids//4)))
        summary['rms_ratio']=float(np.linalg.norm(contrast(v))/np.linalg.norm(contrast(truth)))
        result[name]=summary
    return result

def _scalar(rows,coverage,p):
    result={}
    for name,values in zip(ARMS,p,strict=True):
        counts={}
        for group in ('valid','flip'):
            for side in ('low','high'):
                ids=[];hits=[]
                for i,r in enumerate(rows):
                    a,b=r['cost']
                    if group=='flip':
                        take=list(r['safe'])==([True,False] if side=='low' else [False,True])
                    else:
                        take=r['prefix_min']>=.05 and (b-a>=.01 if side=='low' else a-b>=.01)
                    if take:
                        ids.append(i)
                        if (values[i]<-TIE if side=='low' else values[i]>TIE):hits.append(i)
                counts[group+'_'+side]=dict(ids=ids,hits=hits,n=len(ids),correct=len(hits),
                    layouts=len(set(rows[i]['family'] for i in ids)))
        real=[];est=[]
        for edge in coverage['reverse_edges']:
            f,k=divmod(edge,4)
            u,v=((0,2),(1,3),(0,1),(2,3))[k]
            a,b=4*f+u,4*f+v
            ca,cb=rows[a]['cost'],rows[b]['cost']
            real.append(((ca[0]-ca[1])-(cb[0]-cb[1]))**2)
            est.append((values[b]-values[a])**2)
        counts['rms_ratio']=math.sqrt(math.fsum(est)/math.fsum(real))
        result[name]=counts
    return result

def classify(rows,p,coverage,cold):
    assert len(rows)==192 and coverage['reverse_edges']
    summary=(_scalar if cold else _arrays)(rows,coverage,p)
    h,b=summary['history'],summary['state']
    gates={'response':.5<=h['rms_ratio']<=1.5}
    for side in ('low','high'):
        key='valid_'+side
        x,y=h[key],b[key]
        gates[key]=x['n']>=8 and 4*x['correct']>=3*x['n'] and x['correct']>=y['correct']
        key='flip_'+side
        x,y=h[key],b[key]
        gates[key]=x['n']>=4 and x['layouts']>=3 and 4*x['correct']>=3*x['n']
        if side=='low':gates['flip_low_vs_state']=x['correct']>y['correct']
    return summary,gates
