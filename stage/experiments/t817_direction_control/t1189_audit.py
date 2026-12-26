"""CPU scalar label audit for wheel, slip and pose attribution."""
from t1189_io import *
import numpy as np, gzip
def load_log(path):
    rows={};end=0;decoded=0
    with gzip.open(path,'rt') as f:
        for i,line in enumerate(f,1):
            x=json.loads(line); assert x['step']==i;end=i
            if 500<=i<=700:
                rows[i]=np.asarray(x['qpos'][:13],float);decoded+=1
    out={}
    for k,start in ((5,500),(6,600)):
        m=max(0,min(100,end-start))
        a=np.asarray([rows[i] for i in range(start,start+m+1)],float) if m else np.empty((0,13))
        assert len(a)==m+1 if m else len(a)==0
        out[k]=(a,m)
    return out,end,decoded
def diff_rows(a,b):
    n=min(len(a),len(b));out=[]
    for x,y in zip(a[:n],b[:n]):
        z={k:(x[k]-y[k] if k!='yaw' else wrap(x[k]-y[k])) for k in x}
        out.append(z)
    return out
def run():
    out=start('INDEPENDENT');pred,ph=inputs(out)
    names,paths=names();assert len(names)==572 and names==sorted(names)
    old=load(OLD/'MAIN.json')['findings']; prior=load(OLD/'RESULT.json')
    pairs=old['pairs']; assert len(pairs)==286
    raw={5:{},6:{}}; arms={5:{},6:{}}; decoded=lines=0
    for i,(n,path) in enumerate(zip(names,paths)):
        if i%64==0:health()
        got,end,d=load_log(path); lines+=end;decoded+=d
        for k in (5,6):
            q,m=got[k]; p=pred['COLD'+str(k)][i]
            rows=metric_rows(p,q,m)
            assert len(rows)==m
            h1=rows[:50];h2=rows[50:100]
            raw[k][n]=(h1,h2,m,end)
            arms[k][n]=dict(steps=m,end=end,segments=[summarize(h1),summarize(h2)])
    pair_out={}; inter_out={}
    for k in (5,6):
        for key,(ns,_) in pairs.items():
            a,b=ns
            seg=[]
            for h in (0,1):seg.append(summarize(diff_rows(raw[k][a][h],raw[k][b][h])))
            pair_out.setdefault(key,{})[str(k)]=dict(arms=ns,segments=seg,common_steps=min(raw[k][a][2],raw[k][b][2]))
        bases={}
        for key in pairs:
            base=key.rsplit(':',1)[0]; bases.setdefault(base,[]).append(key)
        for base,ks in bases.items():
            if len(ks)!=2:continue
            low,high=sorted(ks)
            seg=[]
            for h in (0,1):
                # interaction is high-drive pair minus low-drive pair
                x=pair_out[high][str(k)]['segments'][h]; y=pair_out[low][str(k)]['segments'][h]
                # reconstruct vectors from summaries for signed fields
                z={}
                for field in ('res_mm','world_mm','pose_mm','wheel_mm','slip_mm','roll_mm'):
                    z[field]=[a-b for a,b in zip(x[field],y[field])]
                for field in ('yaw_mrad','left_wheel_mm','right_wheel_mm','front_wheel_mm','rear_wheel_mm',
                              'left_slip_mm','right_slip_mm','front_slip_mm','rear_slip_mm'):
                    z[field]=x[field]-y[field]
                z.update(n=min(x['n'],y['n']),identity_max_m=max(x['identity_max_m'],y['identity_max_m']))
                seg.append(z)
            inter_out.setdefault(base,{})[str(k)]=dict(pair_keys=[low,high],segments=seg)
    cases={}
    for n in ('T1097-F0062-V1-B1128','T1097-F0023-V1-B1021'):
        cases[n]={str(k):arms[k][n] for k in (5,6)}
    finish(out,'INDEPENDENT','CPU_WHEEL_SLIP_POSE_AUDIT',read_main=False,physics=0,policy_queries=0,
           findings=dict(arms={n:{str(k):arms[k][n] for k in (5,6)} for n in names},
                         pairs=pair_out,inter=inter_out,groups=prior['groups'],cases=cases,
                         lines=lines,decoded=decoded,windows=[5,6],source_hashes=ph))
if __name__=='__main__':run()
