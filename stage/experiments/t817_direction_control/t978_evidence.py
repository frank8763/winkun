"""Post-exit verification without optimizer or simulator. No candidate selection."""
from pathlib import Path
import os,fcntl,math
import numpy as np
import t978_trial as s
from t978_trial import OUT,AUTH,read,write,fixed,t,cal,guard,TEST,net
from t969_analysis import query_gpu
E=Path(__file__).resolve().parent
R=fixed.RUNS
D=s.base.DOC
REPORT=R/'t978_report'
EXPECTED='ea402e9a672e9d178aae64b377912fe88909f2c39e667a327782351a072d8733'


def timing(fit):
    # Independent scalar identity for the first unclipped derivative w.r.t.
    # head biases. Observed histories are data in the likelihood ratio.
    rows=fit['labels'];models=fit['models']
    n=max(r['decisions'] for r in rows)
    coeff={arm:np.asarray(models[arm]['advantages']) for arm in TEST[1:]}
    parts={k:dict(n=0,changed=0,delta=np.zeros(2)) for k in
           ('both_clear_prefix','reference_only','own_only','both_exposed')}
    grad={arm:np.zeros(2) for arm in TEST[1:]}
    rhs={k:np.zeros(2) for k in ('self','reference')}
    ts=[np.random.default_rng(978000+i).normal(size=(r['decisions'],2)) for i,r in enumerate(rows)]
    def spent(i,k):
        r=rows[i]
        return np.asarray(r['prefix'][k] if k<r['decisions'] else r['costs'])
    j=0;after=0
    for k in range(n):
        for i,r in enumerate(rows):
            if k>=r['decisions']:continue
            own=spent(i,k);ref=spent(i^16,k)
            side=int(own.max()>0)*2+int(ref.max()>0)
            weights=.5+(np.array(rows[i^32]['costs'])+rows[i^48]['costs'])*.5
            delta=coeff['remaining'][j]-coeff['split'][j]
            assert abs(delta-weights@(own-ref))<1.e-12
            scale=1. if k==0 else math.sqrt((1.-net.RHO)/(1.+net.RHO))
            deriv=-(ts[i][k]/net.SIGMA)*scale/(64*84)
            rhs['self']+=deriv*(weights@own)
            rhs['reference']-=deriv*(weights@ref)
            for arm in grad:grad[arm]+=deriv*coeff[arm][j]
            v=list(parts.values())[side];v['n']+=1;v['delta']+=deriv*delta
            if abs(delta)>1e-10:
                v['changed']+=1;after+=int(k>=rows[i^16]['decisions'])
            j+=1
    assert j==len(coeff['split']) and not parts['both_clear_prefix']['changed']
    for arm in grad:np.testing.assert_allclose(grad[arm],models[arm]['first_gradient'][-2:],atol=1e-11,rtol=0)
    np.testing.assert_allclose(grad['remaining']-grad['split'],rhs['self']+rhs['reference'],atol=1e-11,rtol=0)
    for v in parts.values():v['delta']=v['delta'].tolist()
    return dict(parts=parts,changed_after_reference_end=after,derivative_terms={k:v.tolist() for k,v in rhs.items()})

def independent():
    assert fixed.sha(AUTH)==EXPECTED and fixed.base.service.startticks(961449)!='37599602'
    d=read(AUTH);s.leases.verify_inputs(d)
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
    procs=[]
    for f in sorted(OUT.rglob('START.json')):
        v=read(f);assert v['auth']==EXPECTED and fixed.base.service.startticks(v['pid'])!=str(v['ticks'])
        procs.append([str(f.relative_to(OUT)),v['pid'],v['ticks'],v['cpu']])
    assert len(procs)==42
    assert s.end('zero')==s.end('verify') and len(s.end('zero'))==48
    audit=s.end('audit');fit=s.end('fit');score=s.end('score')
    assert audit['state']=='AUDIT_PASS' and not audit['missing']
    assert audit['analysis']==score['analysis'] and audit['score_sha']==fixed.sha(OUT/'score/RESULT.json')
    assert audit['cold_discarded']==18 and audit['actor_updates']=={k:6 for k in TEST[1:]}
    assert read(OUT/'test/FIT_SEAL.json')['sha']==fixed.sha(OUT/'fit/RESULT.json')
    assert audit['states']=={k:net.digest(m['state']) for k,m in fit['models'].items()}
    assert len(set(audit['states'].values()))==3
    evidence={};traces={};frames=0;total=0;active=0
    meta=query_gpu()
    if meta['enabled']:
        import torch
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0)
        meta.update(device=torch.cuda.get_device_name())
    for role,data in [('train',fit['labels']),('test',score['labels'])]:
        for j,r in enumerate(data):
            guard()
            root=OUT/role/f'slot{j%16}'/str(j//16)
            done=read(root/'DONE.json')
            assert r['arm']==done['arm'] and r['key']==done['key']
            assert all(fixed.sha(root/k)==v for k,v in done['hashes'].items())
            g=np.load(root/'geometry.npy',allow_pickle=False)[:,20:23].copy()
            n=len(g)-1;frames+=n+1
            a=np.fromfile(root/'physics.f64','<f8').reshape(n,17)
            with np.load(root/'trace.npz',allow_pickle=False) as z:
                initial=z['states'][0].copy();actions=z['actions'].astype('f8')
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
    assert frames==audit['physics']+192 and len(evidence)==32
    metrics={};pairs={};ix=np.random.default_rng(978).integers(0,32,(10000,32))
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
        if arm==TEST[-1]:continue
        paired=score['analysis']['pairs'][arm]
        for field,codes in [('clear','G'),('goal','GA')]:
            diff=[int(v['arms']['remaining']['code'] in codes)-int(v['arms'][arm]['code'] in codes) for v in evidence.values()]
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
            u=row['remaining'];v=row[arm];n=min(len(u),len(v))
            offsets.append(u[0]-v[0]);means.append(abs(u[:n]-v[:n]).mean(0))
        pairs[arm]=dict(**paired,median_first_abs=np.median(abs(np.array(offsets)),0).tolist(),
             median_matched_abs=np.median(means,0).tolist(),first_negative=(np.array(offsets)<0).sum(0).tolist())
    if meta['enabled']:meta.update(frames=frames,bootstrap=10000,peak_bytes=torch.cuda.max_memory_allocated())
    diag={}
    for field in ('advantages','first_gradient'):
        b,c,diff=[np.array(fit['models'][a][field]) for a in TEST[1:]]
        assert len(c)==(6146 if field=='first_gradient' else total)
        def angle(u,v):return float(u@v/np.linalg.norm(u)/np.linalg.norm(v))
        diag[field]=dict(n=len(c),changed=int((abs(c-diff)>1e-10).sum()),cosine_CD=angle(c,diff),
            rel_change_CD=float(np.linalg.norm(c-diff)/np.linalg.norm(c)),cosine_BC=angle(b,c),cosine_BD=angle(b,diff),
            norms=[float(np.linalg.norm(v)) for v in (b,c,diff)])
        if field=='first_gradient':
            diag[field]['bias_gradients']={arm:v[-2:].tolist() for arm,v in zip(TEST[1:],(b,c,diff))}
    return dict(registered=EXPECTED,procs=procs,frames=frames,physical=audit['physics'],decisions=audit['decisions'],audit=audit['geometry_rechecked'],
       timing=timing(fit),train=audit['train'],metrics=metrics,paired=pairs,history_nonzero=active,diagnostic=diag,passed=audit['analysis']['passed'],
       gate=audit['analysis']['gate'],gpu=meta,rows=evidence,raw_files=len(read(OUT/'LOCAL_READBACK.json')['members']),
       raw_sha=fixed.sha(OUT/'LOCAL_READBACK.json'),sampling={m:read(OUT/m/'SAMPLING.json') for m in ('train','test')},
       waits=sum(read(f)['wait'] for f in OUT.rglob('END.json')),remote_readback=False)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource();result=independent()
        REPORT.mkdir();write(REPORT/'DETAIL.json',result)
        print({k:v for k,v in result.items() if k not in ('procs','rows')})
