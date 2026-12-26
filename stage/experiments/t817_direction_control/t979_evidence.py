"""Post-exit verification without optimizer or simulator. No candidate selection."""
from pathlib import Path
import os,fcntl,math
import numpy as np
import t979_trial as s
from t979_trial import OUT,AUTH,read,write,fixed,t,cal,guard,TEST,net
from t969_analysis import query_gpu
E=Path(__file__).resolve().parent
R=fixed.RUNS
D=s.base.DOC
REPORT=R/'t979_report'
EXPECTED='0e6d3ca9948850ce92b5d44b9c0c7d5968d30f3cde48103798b24bd0f90bf662'


import t979_sampling as plan
from t979_mechanism import diagnose,initial_sensitivity
def independent():
    assert fixed.sha(AUTH)==EXPECTED and fixed.base.service.startticks(969133)!='37711412'
    d=read(AUTH);s.leases.verify_inputs(d)
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
    procs=[]
    for f in sorted(OUT.rglob('START.json')):
        v=read(f);assert v['auth']==EXPECTED and fixed.base.service.startticks(v['pid'])!=str(v['ticks'])
        procs.append([str(f.relative_to(OUT)),v['pid'],v['ticks'],v['cpu']])
    assert len(procs)==42
    assert s.end('zero')==s.end('verify') and len(s.end('zero'))==56
    audit=s.end('audit');fit=s.end('fit');score=s.end('score')
    assert audit['state']=='AUDIT_PASS' and not audit['missing']
    assert audit['analysis']==score['analysis'] and audit['score_sha']==fixed.sha(OUT/'score/RESULT.json')
    assert audit['cold_discarded']==24 and audit['actor_updates']=={k:6 for k in TEST[1:]}
    assert read(OUT/'test/FIT_SEAL.json')['sha']==fixed.sha(OUT/'fit/RESULT.json')
    assert audit['states']=={k:net.digest(m['state']) for k,m in fit['models'].items()}
    assert len(set(audit['states'].values()))==audit['distinct_trained']
    evidence={};traces={};training=[];frames=0;total=0;active=0
    meta=query_gpu()
    if meta['enabled']:
        import torch
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0)
        meta.update(device=torch.cuda.get_device_name())
    for role,data in [('train',fit['labels']),('test',score['labels'])]:
        for j,r in enumerate(data):
            guard()
            slot,idx=plan.LOC[role][j];root=OUT/role/f'slot{slot}'/str(idx)
            done=read(root/'DONE.json')
            assert r['arm']==done['arm'] and r['key']==done['key']
            assert all(fixed.sha(root/k)==v for k,v in done['hashes'].items())
            g=np.load(root/'geometry.npy',allow_pickle=False)[:,20:23].copy()
            n=len(g)-1;frames+=n+1
            a=np.fromfile(root/'physics.f64','<f8').reshape(n,17)
            with np.load(root/'trace.npz',allow_pickle=False) as z:
                states=z['states'];ids=z['ids'];initial=states[0].copy();actions=z['actions'].astype('f8')
                delta=np.linalg.norm(a[:,:2]-z['goal'],axis=1)
            assert n==r['steps'] and n<=8400 and (n+99)//100==len(actions)==r['decisions']
            flag=next(label for yes,label in [(done['contacts'],'collision'),(abs(a[-1,:2]).max()>7.5,'boundary'),
                              (delta[-1]<=.20,'arrival'),(n==8400,'timeout')] if yes)
            assert flag==r['outcome'] and all(delta[:-1]>.20)
            hit=int(done['contacts'][0].rsplit('_',1)[1]) if done['contacts'] else None
            gap=g.min(0)
            if hit is not None:gap[hit]=0.
            assert r['gap']==gap.tolist() and r['contact']==hit
            ok=flag=='arrival' and min(gap)>=.05
            assert r['clear']==ok and r['goal']==(flag=='arrival')
            assert r['stopped']==bool(hit is not None and n>500 and math.dist(a[-501,:2],a[-1,:2])<.025)
            if meta['enabled']:
                z=torch.as_tensor(g,device='cuda')
                minima=torch.cummin(z,dim=0).values
                prefix=(1-minima[:n:100,:2].clamp_min(0)/.1).clamp(0,1)
                np.testing.assert_allclose(prefix.cpu().numpy(),r['prefix'],atol=1.e-12,rtol=0)
                assert np.array_equal(minima[-1].cpu().numpy(),g.min(0))
            if role=='train':
                obs=np.column_stack([1.-states[:,:48].astype('f8'),states[:,48:57],states[:,117:119]])
                echo=np.flatnonzero((ids==1).any(axis=1))
                first=int(echo[0]) if echo.size else None
                events=np.flatnonzero(g[:,1]<.05)
                low=int(events[0]) if events.size else (n if hit==1 else None)
                lead=low-100*first if low is not None and first is not None else -1
                assert obs.shape==(len(actions),59)
                training.append(dict(arm=r['arm'],key=r['key'],seed=done['cal']['seed'],packet=obs[0].tobytes(),
                    input=obs,actions=actions,first_rays=int((ids[0]==1).sum()),rear_count=len(echo),
                    first_echo=first,lead_frames=lead,seen_before_low=lead>0))
                total+=len(actions)
                active+=sum(max(k)>0 for k in r['prefix'])
                continue
            k=r['key'];arm=r['arm']
            if k not in traces:traces[k]=dict(obs=initial)
            assert np.array_equal(traces[k]['obs'],initial)
            traces[k][arm]=actions
            v=evidence.setdefault(k,dict(layout=d['cards'][k]['layout'],arms={}))
            v['arms'][arm]=dict(outcome=flag,code='G' if ok else 'A' if flag=='arrival' else 'F' if hit==0 else 'R' if hit==1 else 'T' if flag=='timeout' else 'X',
                first=actions[0].tolist(),steps=n,minimum_cm=float(gap.min()*100),both_cm=(gap[:2]*100).tolist(),
                at_s=(g[:,:2].argmin(0)*.002).tolist(),stopped=r['stopped'],source=s.base.pin(root))
    assert frames==audit['physics']+256 and len(evidence)==32
    metrics={};pairs={};rng=np.random.default_rng(979)
    assert len(training)==96 and list(evidence)==sorted(evidence)
    strata=[[j for j,k in enumerate(evidence) if evidence[k]['layout']==side] for side in ('front','rear')]
    assert list(map(len,strata))==[16,16]
    ix=np.concatenate([rng.choice(v,(10000,16)) for v in strata],axis=1)
    for arm in TEST:
        ordered=[evidence[k]['arms'][arm] for k in sorted(evidence)]
        counts=score['analysis']['total'][arm]
        def count(tags,layout=None):
            return sum(x['arms'][arm]['code'] in tags for x in evidence.values() if layout is None or x['layout']==layout)
        for key,tags in [('clear','G'),('arrival','GA'),('front','F'),('rear','R'),('collision','FR'),('timeout','T'),('boundary','X')]:
            assert counts[key]==count(tags)
        assert counts['steps']==sum(x['steps'] for x in ordered)
        assert counts['stopped']==sum(x['stopped'] for x in ordered)
        metrics[arm]=dict(**counts,by_side={side:{x:count(z,side) for x,z in [('clear','G'),('arrival','GA'),('crash','FR')]} for side in ['front','rear']})
        for side,stats in metrics[arm]['by_side'].items():
            ref=audit['analysis']['sides'][arm][side]
            assert [stats[v] for v in ('clear','arrival','crash')]==[ref[v] for v in ('clear','arrival','collision')]
        if arm==TEST[-1]:continue
        paired=score['analysis']['pairs'][arm]
        for field,codes in [('clear','G'),('goal','GA')]:
            diff=[int(v['arms'][plan.TARGET]['code'] in codes)-int(v['arms'][arm]['code'] in codes) for v in evidence.values()]
            a=paired[field]
            assert [k for k,z in zip(evidence,diff) if z>0]==a['new']
            assert [k for k,z in zip(evidence,diff) if z<0]==a['lost']
            draws=np.array(diff)[ix].sum(1)
            assert np.percentile(draws*100./32,[2.5,97.5]).tolist()==a['ci_pp']
            if meta['enabled']:
                m=torch.as_tensor(diff,device='cuda')[torch.as_tensor(ix,device='cuda')]
                assert np.array_equal(m.sum(1).cpu().numpy(),draws)
        offsets=[];means=[]
        for row in traces.values():
            u=row[plan.TARGET];v=row[arm];n=min(len(u),len(v))
            offsets.append(u[0]-v[0]);means.append(abs(u[:n]-v[:n]).mean(0))
        pairs[arm]=dict(**paired,median_first_abs=np.median(abs(np.array(offsets)),0).tolist(),
             median_matched_abs=np.median(means,0).tolist(),first_negative=(np.array(offsets)<0).sum(0).tolist())
    if meta['enabled']:meta.update(frames=frames,bootstrap=10000,peak_bytes=torch.cuda.max_memory_allocated())
    interaction={}
    for field,codes in [('clear','G'),('goal','GA')]:
        y=np.array([[int(r['arms'][a]['code'] in codes) for r in evidence.values()] for a in TEST[1:]])
        contrast=(y[3]-y[2])-(y[1]-y[0])
        interaction[field]=dict(net=int(contrast.sum()),ci_pp=np.percentile(contrast[ix].sum(1)*100./32,[2.5,97.5]).tolist())
    assert interaction==audit['analysis']['interaction']
    mechanism=diagnose(fit,training)
    mechanism["first_packet"]=initial_sensitivity(fit,training,traces)
    diag={}
    for k,arm in enumerate(TEST[1:]):
        m=fit['models'][arm]
        assert len(m['first_gradient'])==6146 and len(m['updates'])==6
        for other in TEST[1:k+1]:
            x,y=[np.asarray(fit['models'][a]['first_gradient']) for a in [arm,other]]
            diag[arm+' vs '+other]=dict(cosine=float(x@y/np.linalg.norm(x)/np.linalg.norm(y)),
                relative_norm=float(np.linalg.norm(x-y)/np.linalg.norm(y)))
    return dict(registered=EXPECTED,procs=procs,frames=frames,physical=audit['physics'],decisions=audit['decisions'],audit=audit['geometry_rechecked'],
       support=fit['support'],mechanism=mechanism,interaction=interaction,train=audit['train'],test=audit['test'],metrics=metrics,paired=pairs,history_nonzero=active,diagnostic=diag,passed=audit['analysis']['passed'],
       gate=audit['analysis']['gate'],gpu=meta,rows=evidence,raw_files=len(read(OUT/'LOCAL_READBACK.json')['members']),
       raw_sha=fixed.sha(OUT/'LOCAL_READBACK.json'),sampling={m:read(OUT/m/'SAMPLING.json') for m in ('train','test')},
       waits=sum(read(f)['wait'] for f in OUT.rglob('END.json')),remote_readback=False)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource();result=independent()
        REPORT.mkdir();write(REPORT/'DETAIL.json',result)
        print({k:v for k,v in result.items() if k not in ('procs','rows','mechanism')})
