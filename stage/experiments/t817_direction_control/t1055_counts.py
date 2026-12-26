"""Matrix audit. Group all rows by layout before uncertainty resampling."""
import numpy as np
def ids(x):return np.flatnonzero(x).tolist()
def sign(x):return (x>1.e-6).astype(int)-(x< -1.e-6).astype(int)
def assess(rows,pred,old):
    valid=np.ones(64,bool);valid[old['meta']['missing']]=False
    i=np.arange(64)
    gap=np.array([[v['gap'] for v in r['arms'][3:1:-1]] for r in rows])
    safe=np.array([[v['clear'] for v in r['arms'][3:1:-1]] for r in rows],bool)
    contact=np.array([[v['contact'] is not None for v in r['arms'][3:1:-1]] for r in rows])
    truth=(gap[:,1].min(1)-gap[:,0].min(1))*1000
    y=sign(truth)
    detect={k:sign(np.array(old['samples'][k]['delta_mm'])) for k in ('base','update')}
    methods={k:np.array([[r[k] for r in x] for x in pred['controls']],bool)&valid[:,None] for k in ['raw','matched','adaptive']}
    methods['legacy']=np.array([v['allow'] for v in pred['bounded']],bool)&valid[:,None]
    assert np.array_equal(methods['raw'],old['samples']['update']['allow'])
    group={'all':i>=0,'positive':i%2==0,'negative':i%2!=0,'slower':i%4<2,'faster':i%4>=2}
    bucket={};margins=[]
    for key,allow in methods.items():
        assert not (allow&~methods['raw']).any()
        by={}
        for title,mask in group.items():
            rec=[]
            for j in [0,1]:
                good=safe[:,j]&mask;accepted=allow[:,j]&mask
                wrong=accepted&~good
                rec.append(dict(safe=int(good.sum()),keep=ids(good&accepted),unsafe=ids(wrong),
                   contact=ids(wrong&contact[:,j]),front=ids(wrong&(gap[:,j,0]<.05)),rear=ids(wrong&(gap[:,j,1]<.05))))
            by[title]=rec
        bucket[key]=by
    for j in (0,1):
        xx=[pred['controls'][n][j]['margin']*1000 for n in ids(methods['raw'][:,j])]
        margins.append(np.percentile(xx,[0,50,100]).tolist() if xx else None)
    a=i[(i%4<2)&valid&valid[i^2]];b=a+2
    rev=y[a]*y[b]<0;stable=y[a]*y[b]>0
    s=safe[:,1].astype(int)-safe[:,0].astype(int)
    masks={'reverse':rev,'material':rev&(abs(truth[a])>1)&(abs(truth[b])>1),'same':stable,
           'tie':~(rev|stable),'exclusive':s[a]*s[b]<0}
    pairs={}
    for name,mask in masks.items():
        p=a[mask];part=dict(slow=p.tolist(),layouts=sorted(set((p//8).tolist())),positive=int((p%2==0).sum()))
        for tag,z in detect.items():part[tag]=p[(z[p]==y[p])&(z[p+2]==y[p+2])].tolist()
        if name=='exclusive':
            for tag,allow in methods.items():
                d=allow[:,1].astype(int)-allow[:,0].astype(int)
                part[tag]=p[(d[p]==s[p])&(d[p+2]==s[p+2])].tolist()
        pairs[name]=part
    rear=old['pairs']['rear']
    assert len(pairs['reverse']['slow'])==rear['reverse'] and len(pairs['same']['slow'])==rear['same']
    for k in detect:
        for kind in ('reverse','same'):assert len(pairs[kind][k])==rear[k][kind+'_both']
    rng=np.random.default_rng(1048)
    ix=np.column_stack([rng.choice(l,(10000,len(l))) for l in ([0,1],[2,3],[4,5,6,7])])
    den=safe.reshape(8,8,2).sum(1)
    ci={}
    for key in ('matched','legacy','raw'):
        gain=((methods['adaptive'].astype(int)-methods[key].astype(int))*safe).reshape(8,8,2).sum(1)
        delta=np.c_[gain,gain.sum(1)][ix].sum(1)
        count=np.c_[den,den.sum(1)][ix].sum(1)
        ci[key]=[]
        for j in range(3):
            mask=count[:,j]>0
            x=100.*delta[mask,j]/count[mask,j]
            ci[key].append(dict(empty=int((~mask).sum()),bounds=np.quantile(x,[.025,.975]).tolist() if len(x) else None))
    x=bucket['adaptive']['all'];m=bucket['matched']['all'];r=pairs['reverse']
    enough=bool(valid.sum()>=61 and len(old['meta']['used'])>=61 and len(a)>=30)
    g=dict(coverage=enough,safe_support=all(v['safe']>=8 for v in x),zero=all(not v['unsafe'] for v in x),
           retention=all(v['safe'] and 10*len(v['keep'])>=9*v['safe'] for v in x),
           no_drop=all(len(u['keep'])>=len(v['keep']) for u,v in zip(x,m)),
           extra=any(len(u['keep'])>len(v['keep']) for u,v in zip(x,m)),
           no_new=all(set(u['unsafe'])<=set(v['unsafe']) for u,v in zip(x,m)))
    h=dict(coverage=enough,layouts=len(r['layouts'])>=3,count=len(r['slow'])>=4,sides=0<r['positive']<len(r['slow']),
        same_support=len(pairs['same']['slow'])>=8,reverse_rate=bool(r['slow']) and 4*len(r['update'])>=3*len(r['slow']),
        reverse_gain=len(r['update'])>len(r['base']),same=len(pairs['same']['update'])>=len(pairs['same']['base']),
        both_rmse=all(v is not None and u is not None and v<u for v,u in zip(rear['update']['by_side'],rear['base']['by_side'])),
        interval=old['gates']['interval'],non_ties=old['gates']['non_ties'],ties=old['gates']['ties'])
    return dict(permission=bucket,pairs=pairs,margin_mm=margins,retention_gates=g,reversal_gates=h,interval_pp=ci)
