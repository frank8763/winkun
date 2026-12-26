"""After the geometry seal: common failures, no label-dependent design."""
from t1309_stress import cohort
from t1309_intervals import unpack,load,sha,verify,resource
from itertools import combinations
from math import comb
import collections
import numpy as np

def result(n,count,peak,key,keys):
    return dict(scenarios=n,damaging=count,lost_max=peak,kept_min=len(keys)-peak,witness=list(key) if peak else [])
def coldscore(rows,groups,out):
    ids=sorted(rows)
    masks={tag:sum(1<<ids.index(n) for n in names) for tag,names in groups.items()}
    singles=[[0]*760 for _ in range(2)]
    pair=[collections.defaultdict(int) for _ in range(2)]
    cut=collections.defaultdict(int)
    for j,name in enumerate(ids):
        row=rows[name]
        for m in range(2):
            for ev in row[m]:
                if len(ev)==1:singles[m][ev[0]]|=1<<j
                else:pair[m][tuple(ev)]|=1<<j
        for v in row[2]:cut[tuple(v)]|=1<<j
    counts={g:[[0,0,()] for _ in range(5)] for g in groups}
    def update(rec,size,key):
        if size:
            rec[0]+=1
            if size>rec[1]:rec[1]=size;rec[2]=key
    for i in range(759):
        if i%100==0:resource(out)
        for j in range(i+1,760):
            key=(i,j)
            l=singles[0][i]|singles[0][j]|pair[0].get(key,0)
            r=singles[1][i]|singles[1][j]|pair[1].get(key,0)
            if not l|r:continue
            for g,m in masks.items():
                x=(l&m).bit_count();y=(r&m).bit_count()
                vals=(x,y,((l|r)&m).bit_count(),((l&r)&m).bit_count(),min(x,y))
                for rec,z in zip(counts[g],vals):update(rec,z,key)
    n=sum(comb(sum(i%32!=f for i in range(760)),2) for f in range(32))
    ans={}
    for g,names in groups.items():
        t=[0,0,()]
        for key in sorted(cut):
            f,i,j=key
            assert i%32!=f and j%32!=f and i<j
            update(t,(cut[key]&masks[g]).bit_count(),key)
        ans[g]={k:result(288420,*v,names) for k,v in zip(['even','odd','both','either','one_global_side'],counts[g])}
        ans[g]['compound']=result(n,*t,names)
    return ans

def primary(rows,groups,out):
    import torch as t
    names=sorted(rows);p=len(names)
    def mat(*s):return t.zeros(s,device='cuda',dtype=t.bool)
    single=np.zeros((2,760,p),dtype=bool)
    sparse=[];cuts=[]
    for col,key in enumerate(names):
        a,b,c=rows[key]
        for m,events in enumerate([a,b]):
            for ev in events:
                if len(ev)==1:single[m,ev[0],col]=True
                else:
                    u,v=ev
                    index=u*(1519-u)//2+v-u-1
                    sparse.append((m,index,col))
        for f,i,j in c:cuts.append((f,i,j,col))
    z=t.as_tensor(single,device='cuda')
    failure=mat(2,288420,p)
    ii,jj=t.triu_indices(760,760,offset=1,device='cuda')
    assert len(ii)==288420
    for lo in range(0,len(ii),8192):
        u=slice(lo,lo+8192)
        failure[:,u,:]=z[:,ii[u],:]|z[:,jj[u],:]
    if sparse:
        a,b,c=t.as_tensor(sparse,device='cuda').T
        failure[a,b,c]=True
    allkeys=sorted(set((f,i,j) for f,i,j,v in cuts))
    cm=mat(len(allkeys),p)
    index={k:i for i,k in enumerate(allkeys)}
    if cuts:
        a,b=t.as_tensor([(index[f,i,j],v) for f,i,j,v in cuts],device='cuda').T
        cm[a,b]=True
    ans={}
    total=24*comb(760-24,2)+8*comb(760-23,2)
    for tag,keys in groups.items():
        resource(out)
        idx=t.as_tensor([names.index(k) for k in keys],device='cuda')
        left,right=failure.index_select(2,idx).unbind()
        x=left.sum(1,dtype=t.int32);y=right.sum(1,dtype=t.int32)
        metrics=[x,y,(left|right).sum(1,dtype=t.int32),(left&right).sum(1,dtype=t.int32),t.minimum(x,y)]
        values={}
        for k,m in zip(('even','odd','both','either','one_global_side'),metrics):
            j=int(m.argmax().item())
            values[k]=result(len(ii),int(m.count_nonzero().item()),int(m[j].item()),(int(ii[j].item()),int(jj[j].item())),keys)
        h=cm.index_select(1,idx).sum(1)
        at=int(h.argmax().item()) if len(h) else 0
        values['compound']=result(total,int(h.count_nonzero().item()),int(h[at].item()) if len(h) else 0,allkeys[at] if len(h) else (),keys)
        ans[tag]=values
    return ans

def score(out,cold):
    seal=load(out/'SEAL.json');verify(seal['files'])
    v=unpack(load(out/('COLD_GEO.json' if cold else 'MAIN_GEO.json'))['compressed'])
    rows=v['failures']
    groups,context=cohort(cold,sorted(rows))
    summary=(coldscore if cold else primary)(rows,groups,out)
    return dict(summary=summary,groups=groups,context=context,seal=sha(out/'SEAL.json'))
