"""Separate CUDA matrix evaluation and vector moment decomposition."""
from t1206_transfer import *
from t1205_hot_fixed import channels, gpu
import torch as t
import re

def predict(src):
    (_,keys),_,fold,nh=context(src,'MAIN')
    x,s,w,p,g=feature_data('MAIN')
    outs=np.zeros((648,300,4))
    cases={}
    paths=array(G/'MAIN6.npy')
    records=load(G/'MAIN6.json')['findings']
    indices=np.array([keys.index(n) for n in CASES])
    for f in range(5):
        health()
        sel=np.where(fold[:648]==f)[0]
        mu,sd=gpu(s[f]).unbind(0)
        z=((gpu(x[sel])-mu)/sd).clamp(-6,6)
        W=gpu(w[f])
        outs[sel]=(t.matmul(z,W[:,1:])+W[:,:1]).transpose(0,1).cpu().numpy()
        for idx in indices:
            if fold[idx+648]!=f:continue
            k=keys[idx]
            zz=((gpu(x[idx+648])-mu)/sd).clamp(-6,6)
            flow=t.cat([zz.new_ones(1),zz])*W[299,:,1]
            blocks=[float(v.sum().item()) for v in t.split(flow,[1,45,9,5,7,7])]
            theta=float(p[idx,-1,1])
            assert abs(theta-sum(blocks))<=1e-9
            seq=paths[idx];a,b,c,d=seq[0,3:7]
            yaw=np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d))
            base=np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])@(seq[299,:2]-seq[0,:2])
            human=np.reshape(records[k]['people'][1],(2,2))
            pos=np.array([1.,.6])@human-base
            gap=g[:,idx,:,1]*1e3
            delta=gap[1:,-1]-gap[0,-1]
            diff=np.append(delta,delta[-1]-delta[:3].sum())
            cases[k]=dict(fold=f,terms=blocks,pred=theta,person_xy_m=pos.tolist(),gaps_mm=gap[:,-1].tolist(),
                change_mm=diff.tolist(),slope=None if abs(theta)<=1e-10 else float(delta[1]/theta),
                min_mm=np.min(gap,axis=1).tolist())
    assert len(cases)==9
    return outs,dict(histories=nh,rows=len(x),details=cases)
def extract(src,keys):
    state=np.zeros((len(keys),300,13));state[:,:,3]=1
    stop=np.zeros(len(keys),dtype='int64')
    for i,n in enumerate(keys):
        if i%90==0:health()
        filename=(ROOT/src['files']['grid'][n]).parent/'ticks.jsonl.gz'
        last=None
        with gzip.open(filename,'rb') as f:
            for j,b in enumerate(f,1):
                if j<600:continue
                assert int(re.search(rb'"step":(\d+)',b)[1])==j
                assert abs(float(re.search(rb'"time":([-+0-9.eE]+)',b)[1])-j/500)<1e-10
                if last is not None:
                    state[i,j-601]=np.fromstring(last.split(b'"qpos":[',1)[1].partition(b']')[0],count=13,sep=',')
                last=b
        stop[i]=j-600
    assert (stop+600).sum()==482808 and (stop==300).sum()==384
    contract=load(MOD)
    prior=channels(array(G/'MAIN6.npy')[:,:300],contract)[:,:,CH]
    return channels(state,contract)[:,:,CH]-prior,stop

def vector_stats(a,b):
    # a = required correction. b = predicted correction.
    base=a.abs();new=(a-b).abs()
    def moments(z):
        q=t.quantile(z.abs(),gpu([.5,.9]),dim=0,interpolation='linear')
        return t.stack([z.mean(0),z.std(0,unbiased=False),q[0],q[1]],1).tolist()
    ar,ap=moments(a),moments(b)
    mae,maej=base.mean(0),new.mean(0)
    ms,msj=(a*a).mean(0),((a-b)**2).mean(0)
    rm,rj=ms.sqrt(),msj.sqrt()
    en=(b*b).mean(0)
    ga=2*(a*b).mean(0)
    d1=new-base;d2=new**2-base**2
    assert (en-ga-msj+ms).abs().max().item()<=1e-9
    assert ((rj-rm)*(rj+rm)-(msj-ms)).abs().max().item()<=1e-9
    active=b.abs()>1e-10
    right=(a*b>0)&active
    sets=[~active,active&~right,right&(b.abs()>2*base),right&(b.abs()<=2*base)]
    cnt=t.stack([m.sum(0) for m in sets])
    da=t.stack([(d1*m).mean(0) for m in sets])
    ds=t.stack([(d2*m).mean(0) for m in sets])
    assert (cnt.sum(0)==len(a)).all().item()
    assert (da.sum(0)-maej+mae).abs().max().item()<=1e-9
    assert (ds.sum(0)-msj+ms).abs().max().item()<=1e-9
    fields=['base_mae','joint_mae','base_rmse','joint_rmse','delta_mae','delta_mse','delta_rmse','energy','gain']
    vals=t.stack([mae,maej,rm,rj,maej-mae,msj-ms,rj-rm,en,ga],1).tolist()
    n1,y1,y2=cnt.tolist(),da.tolist(),ds.tolist()
    return {k:dict(r=ar[i],p=ap[i],classes={z:[n1[j][i],y1[j][i],y2[j][i]] for j,z in enumerate(GROUPS)},
                  **dict(zip(fields,vals[i]))) for i,k in enumerate(LABELS)}
def tables(r,p,l,fold,fam):
    ar,step=np.where(np.arange(300)<l[:,None])
    a=gpu(r[ar,step]);b=gpu(p[ar,step])
    result={}
    member=fold[ar]
    for n in NAMES:
        if n=='prefix':pick=np.ones(len(step),dtype=bool)
        elif n=='terminal':pick=step==299
        elif n.startswith('steps'):
            _,u,v=n.split('_')
            pick=(step>=int(u)-1)&(step<int(v))
        else:pick=member==int(n[-1])
        ii=t.as_tensor(np.flatnonzero(pick),device='cuda')
        result[n]=dict(n=len(ii),arms=int(len(np.unique(ar[pick]))),**vector_stats(a[ii],b[ii]))
    cell=fam[ar]*300+step
    bins=np.bincount(cell,minlength=9600)
    stack=t.stack([a.abs(),a.square(),(a-b).abs()-a.abs(),(a-b).square()-a.square()],2).cpu().numpy()
    mean=np.array([np.bincount(cell,weights=col,minlength=9600)/np.maximum(1,bins)
                    for col in stack.reshape(len(ar),16).T]).T.reshape(9600,4,4)
    return result,(bins,mean)
def compose(old,new):
    out={}
    for z,sl in [('prefix',slice(None)),('terminal',slice(299,None,300))]:
        a,x=[m[sl] for m in old];b,y=[m[sl] for m in new]
        shared=(a>0)&(b>0)
        u=a/a.sum();v=b/b.sum()
        def wt(p,m):return np.tensordot(p,m,axes=1)
        inside=wt((v+u)*shared,y-x)/2
        mix=wt((v-u)*shared,y+x)/2
        outside=wt(v*(a==0),y)-wt(u*(b==0),x)
        assert np.max(abs(inside+mix+outside-wt(v,y)+wt(u,x)))<=1e-9
        out[z]=dict(cell_counts=[int(shared.sum()),int(((a>0)&~shared).sum()),int(((b>0)&~shared).sum())],
                    shared_points=[int(a[shared].sum()),int(b[shared].sum())],terms=np.stack([inside,mix,outside]).tolist())
    return out
def analyze(src):
    (_,grid),fam,fold,_=context(src,'MAIN')
    p,q,l,r,old=post(src,'MAIN')
    d,h=extract(src,grid)
    o,orig=tables(r,p,l,fold[:648],fam[:648])
    health()
    g,cell=tables(d,q,h,fold[648:],fam[648:])
    checked=check_prior(d,q,h,grid,old,g)
    cas=load(O/'MAIN_READ.json')['findings']['details']
    for k,entry in cas.items():
        i=grid.index(k)
        assert h[i]==300 and np.max(abs(np.subtract(entry['gaps_mm'],entry['min_mm'])))<=1e-9
        e=-float(d[i,-1,1])
        entry.update(required=-e,before=e,after=e+float(q[i,-1,1]))
    y=np.subtract(cas['T1097-F0062-V1-B1128']['gaps_mm'],cas['T1097-F0023-V1-B1021']['gaps_mm'])
    return dict(original=o,grid=g,cases=cas,order_mm=y.tolist(),distribution=compose(orig,cell)),checked
