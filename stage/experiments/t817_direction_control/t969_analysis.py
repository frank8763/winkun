"""T969. Paired held-out safety calibration. The action heads are training diagnostics only."""
import os,math,hashlib,subprocess
import numpy as np
import t967_readout as prev
from t968_analysis import ARMS,describe,category,stats,calibrated
from t952_trial import read,write,fixed
EPS=.0001
UUID='GPU-07e34f12-1587-473d-2001-3c6b48c11189'

def assignment():
    # Preserve the scientific order, rotate geometry across slots. CPU 14 also supervises.
    bins=[[] for _ in range(16)]
    for j in range(1024):
        b,k=divmod(j,16)
        bins[(k-b)%16].append(j)
    other=[i for i in range(16) if i!=6]
    for i in range(24):
        bins[other[i%15]].append(bins[6].pop())
    loc={j:(s,n) for s,lst in enumerate(bins) for n,j in enumerate(lst)}
    assert sorted(loc)==list(range(1024)) and len(set(loc.values()))==1024
    return bins,loc
BINS,LOC=assignment()

def query_gpu():
    def smi(query):
        return subprocess.check_output(['nvidia-smi','-i',UUID,'--query-'+query,'--format=csv,noheader,nounits'],text=True,timeout=10).strip()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID:return dict(enabled=False,reason='not_requested')
    try:
        free=int(smi('gpu=memory.free'));busy=bool(smi('compute-apps=pid'))
    except (OSError,ValueError,subprocess.SubprocessError) as e:
        return dict(enabled=False,reason=type(e).__name__)
    return dict(enabled=free>=2048 and not busy,free_MiB=free,other_compute=busy,uuid=UUID)

def folds():
    idx=np.arange(128).reshape(8,16)
    return np.stack([np.delete(idx,i,axis=0).ravel() for i in range(8)]),idx

def gpu_crosscheck(x,y,oof,idx,counts):
    meta=query_gpu()
    if not meta['enabled']:return meta
    import torch
    torch.set_num_threads(1)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.15,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    a,b=folds()
    def tensor(v):return torch.as_tensor(v,device='cuda:0')
    tr=tensor(x[a]);va=tensor(x[b]);target=tensor(y[a]);mu=target.mean(1,keepdim=True)
    # Direct FP64 distances. All 8 leave-group-out solves run in one batch.
    def d2(u,v):return torch.cdist(u,v,p=2,compute_mode='donot_use_mm_for_euclid_dist').square()
    dist=d2(tr,tr);mask=~torch.eye(112,dtype=torch.bool,device='cuda')
    off=dist[:,mask];assert torch.all(off>0).item()
    bandwidth=torch.quantile(off,.5,dim=1).view(8,1,1)
    mat=torch.exp(-dist/bandwidth)+.1*torch.eye(112,dtype=torch.float64,device='cuda')
    coeff=torch.linalg.solve(mat,target-mu)
    forecast=(torch.exp(-d2(va,tr)/bandwidth)@coeff+mu).reshape(128,4).cpu().numpy()
    np.testing.assert_allclose(forecast,oof,rtol=0,atol=1.e-10)
    resampled=tensor(counts)[tensor(idx)].sum(dim=1).cpu().numpy()
    assert np.array_equal(resampled,counts[idx].sum(1))
    torch.cuda.synchronize()
    return dict(**meta,device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
        precision='float64',oof_max_abs_m=float(np.max(abs(forecast-oof))),folds=8,
        bootstrap_matches=len(idx),peak_allocated_bytes=torch.cuda.max_memory_allocated())

def fit_oof(x,y,guard,cold):
    tr,va=folds();p=np.full_like(y,np.nan);models=[]
    for i,(a,b) in enumerate(zip(tr,va)):
        assert len(set(a//2))==56 and set(a//2).isdisjoint(b//2) and len(set(b//2))==8
        model,val=prev.infer(x[a],y[a],x[b],guard,cold)
        p[b]=val['conditioned']
        models.append(dict(held_out_pairs=sorted(set((b//2).tolist())),model=model))
    assert np.isfinite(p).all()
    return p,models

def calibrate(y,m,s,cold):
    assert s.shape==m.shape==y.shape==(64,4) and np.isfinite(s).all() and (s>0).all()
    scores=np.maximum(0.,((m-y)/s).reshape(32,8).max(1));q=float(np.sort(scores)[29])
    if cold:
        rank=sorted(max([0.]+[(float(m[i,j])-float(y[i,j]))/float(s[i,j])
               for i in [k,k+1] for j in range(4)]) for k in range(0,64,2))[29]
        assert q==rank
    return q,scores.tolist()

def split_metrics(y,p,contact,layouts,cold):
    safe=y>=.05;ok=p>=.05
    a=safe[:,:2].any(1);b=safe[:,2:].any(1)
    groups=dict(all=np.ones(len(a),bool),brake=a&~b,drive=b&~a,both=a&b,neither=~(a|b))
    groups.update({t:layouts==t for t in ['flank','cross_front','cross_back']})
    rows={}
    for name,ii in groups.items():
        rows[name]=dict(roots=int(ii.sum()),feasible=int((a|b)[ii].sum()),retained=int((safe&ok)[ii].any(1).sum()),
          unsafe=int((~safe)[ii].sum()),miss=int((~safe&ok)[ii].sum()),contacts=int(contact[ii].sum()),
          contact_miss=int((contact&ok)[ii].sum()),false_release=int((~(a|b)&ok.any(1))[ii].sum()),
          flagged=int((~ok)[ii].sum()),accepted=int(ok[ii].sum()))
        if cold:
            z=[(t,r) for t,r,k in zip(y.tolist(),p.tolist(),ii) if k]
            assert sum(any(t>=.05 and r>=.05 for t,r in zip(ts,rs)) for ts,rs in z)==rows[name]['retained']
            if name in ('brake','drive','both','neither'):
                assert len(z)==sum(category([t>=.05 for t in ts])==name for ts in y)
    return rows

def minimum_features(h):
    # The ten pre-decision laser packets are unordered. The last packet stays intact.
    return np.r_[np.min(h[:10,:48],axis=0).astype(float),prev.features(h,'last')]

def intervals(idx,counts):
    sums=counts[idx].sum(1)
    def ci(col):
        ok=sums[:,0]>0
        return dict(valid=int(ok.sum()),limits=np.quantile(sums[ok,col]/sums[ok,0],[.025,.975]).tolist() if ok.any() else None)
    return dict(fixed=ci(1),adaptive=ci(2),gain=ci(3))

def test():
    h=np.zeros((11,120));h[1,2]=.7
    g=h.copy();g[:10]=h[:10][::-1]
    assert np.array_equal(minimum_features(h),minimum_features(g))
    assert not np.array_equal(prev.features(h,'history'),prev.features(g,'history'))
    a=np.arange(32.).repeat(8).reshape(64,4);zero=a*0
    for c in [1.,.0125]:
        q,_=calibrate(zero,a,zero+c,True);assert abs(q*c-29)<1.e-12
    y=np.tile([[0.,.02,.06,.09],[.07,.08,.02,.04]],(32,1))
    w=split_metrics(y,y,y==0,np.array(['flank']*64),True)
    assert w['brake']['retained']==w['drive']['retained']==32
    return dict(synthetic_only=True,rank=30,floor_m=EPS,slot_counts=list(map(len,BINS)))


def evaluate(out,d,record,cold,guard):
    report=record['analysis']
    if not report['quality']:
        return dict(gate=dict(quality=False),solves=0,passed=False,reason='PAIR_INPUT_MISMATCH')
    roots=record['data']['roots'];keys=sorted(roots)
    assert keys==[f'P{i:03d}'+tag for i in range(128) for tag in 'ab']
    packets=[];truth=[];contacts=[]
    for i,k in enumerate(keys):
        guard()
        # The audit uses a different arm, checked against the within-root prefix digest.
        j=i+(768 if cold else 0)
        sl,no=LOC[j];ep=out/'measure'/f'slot{sl}'/str(no)
        r=read(ep/'DONE.json')
        assert r['key']==k and fixed.sha(ep/'trace.npz')==r['hashes']['trace.npz']
        with np.load(ep/'trace.npz',allow_pickle=False) as f:packets.append(f['states'][:11].copy())
        ar=[roots[k]['arms'][a] for a in ARMS]
        truth.append([0. if a['hit'] else min(.25,max(0.,min(a['gap']))) for a in ar])
        contacts.append([bool(a['hit']) for a in ar])
        assert category([x>=.05 for x in truth[-1]])==report['labels'][k]['category']
        assert d['cards'][k]['split']==('fit' if i<128 else 'calibrate' if i<192 else 'test')
    h=np.stack(packets);y=np.array(truth);hit=np.array(contacts)
    yt=y[192:];ct=hit[192:];feasible=(yt>=.05).any(1)
    opp=np.array([report['pairs'][f'P{i:03d}']['opposite'] for i in range(96,128)])
    n=int(opp.sum());nf=int(feasible.sum())
    denom=dict(pairs=32,opposite=n,feasible=nf,none=64-nf,unsafe=int((yt<.05).sum()),
        safe=int((yt>=.05).sum()),contacts=int(ct.sum()))
    x=np.stack([prev.features(v,'history') for v in h])
    u=np.stack([minimum_features(v) for v in h])
    m,p=prev.infer(x[:128],y[:128],x[128:],guard,cold)
    oof,models=fit_oof(x[:128],y[:128],guard,cold)
    labels=np.log(np.maximum(EPS,abs(y[:128]-oof)))
    scale_model,logp=prev.infer(x[:128],labels,x[128:],guard,cold)
    min_model,minp=prev.infer(u[:128],y[:128],u[128:],guard,cold)
    mu=np.asarray(p['conditioned']);s=np.maximum(EPS,np.exp(logp['conditioned']))
    assert np.isfinite(mu).all() and np.isfinite(s).all()
    yc=y[128:192]
    cut,cs=calibrated(yc,mu[:64])
    q,qs=calibrate(yc,mu[:64],s[:64],cold)
    constant,_=calibrate(yc,mu[:64],np.full_like(yc,.01),cold)
    np.testing.assert_allclose(mu[64:]-cut,mu[64:]-constant*.01,atol=1.e-12,rtol=0)
    assert np.array_equal(mu[64:]-cut>=.05,mu[64:]-constant*.01>=.05)
    cal=dict(fixed_cut_m=cut,adaptive_q=q,fixed_scores=cs,adaptive_scores=qs,constant_q=constant,
        pred=mu[:64].tolist(),scale=s[:64].tolist())
    layouts=np.array([roots[k]['layout'] for k in keys]);metric={};detail={};strata={};cal_groups={}
    test_m=mu[64:];test_s=s[64:]
    for tag,arr in [('raw',mu),('fixed',mu-cut),('adaptive',mu-q*s),('unordered',np.asarray(minp['conditioned']))]:
        guard();assert np.isfinite(arr).all()
        metric[tag],detail[tag]=stats(yt,arr[64:],ct,opp,cold)
        strata[tag]=split_metrics(yt,arr[64:],ct,layouts[192:],cold)
        cal_groups[tag]=split_metrics(yc,arr[:64],hit[128:192],layouts[128:192],cold)
        for name in ['retained','miss','false_release','contact_miss']:
            assert strata[tag]['all'][name]==metric[tag][name]
    training_oof=split_metrics(y[:128],oof,hit[:128],layouts[:128],cold)
    counts=np.column_stack([feasible.reshape(32,2).sum(1),detail['fixed']['pair_retained'],
        detail['adaptive']['pair_retained'],np.subtract(detail['adaptive']['pair_retained'],detail['fixed']['pair_retained'])])
    idx=np.random.default_rng(969).integers(0,32,(10000,32))
    ci=intervals(idx,counts)
    if not cold:
        guard()
        gpu=gpu_crosscheck(x[:128],y[:128],oof,idx,counts)
        write(out/'predict/GPU.json',gpu)
    else:
        gpu=read(out/'predict/GPU.json')
        if gpu['enabled']:assert gpu['bootstrap_matches']==10000 and gpu['oof_max_abs_m']<=1.e-10
        rng=np.random.default_rng(969)
        draws=rng.integers(0,32,(10000,32))
        totals=counts[draws].sum(1)
        valid=[float(b)/float(a) for a,_,_,b in totals if a>0]
        assert len(valid)==ci['gain']['valid']
        if valid:np.testing.assert_allclose(np.percentile(valid,[2.5,97.5]),ci['gain']['limits'],atol=1.e-14,rtol=0)
    a=metric['adaptive'];b=metric['fixed'];group=strata['adaptive']
    gate=dict(quality=True,enough_pairs=n>=8,enough_none=64-nf>=4,
        enough_brake=group['brake']['roots']>=8,enough_drive=group['drive']['roots']>=8,
        zero_miss=a['miss']==0,zero_contact_miss=a['contact_miss']==0,no_false_release=a['false_release']==0,
        retention=nf>0 and 5*a['retained']>=4*nf,
        brake=4*group['brake']['retained']>=3*group['brake']['roots'],
        drive=4*group['drive']['retained']>=3*group['drive']['roots'],gain=a['retained']>b['retained'])
    return dict(gate=gate,passed=all(gate.values()),denom=denom,metrics=metric,interval=ci,keys=keys,
       calibration=cal,models=dict(location=m,scale=scale_model,unordered=min_model,crossfit=models),
       solves=11,truth=truth,contacts=contacts,details=detail,scales=test_s.tolist(),oof=oof.tolist(),
       groups=strata,calibration_groups=cal_groups,training_oof=training_oof,counts=counts.tolist())
