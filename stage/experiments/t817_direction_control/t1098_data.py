"""Build a pre-action-only feature matrix and an immutable audit trail from T1097."""
import sys,math,os,json,hashlib,collections,functools,time
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
import t1091_r1_cold as cold
from t1096_cold import NEW as S,retired
O=x.RUNS/'t1098_readout'
D=O/'preflight'
PROTO=x.DOC/'T1098_READOUT_PROTOCOL.md'
A=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
XY=np.stack([np.cos(A),np.sin(A)],1)
def sha(p):return x.sha(p)
def pins(files):return {str(p.relative_to(x.ROOT)):sha(p) for p in files}
def rows():
    return [json.loads(z) for z in (D/'manifest.jsonl').read_text().splitlines()]
def readout(history):
    # A fixed-radius circle has two chord solutions. Choose the center beyond the near surface.
    h=np.asarray(history)
    tracks=[[],[]]
    for j,r in enumerate(h):
        rng=r[:48]*6
        hits=(rng<1.5)&(rng>0)
        for sign in [-1,1]:
            ids=np.flatnonzero(hits & (sign*A>0))
            if len(ids)<2:continue
            i,k=ids[0],ids[-1]
            p,q=rng[i]*XY[i],rng[k]*XY[k]
            v=q-p
            length=np.linalg.norm(v)
            if not 1e-6<length<=.44001:continue
            mid=(q+p)/2
            n=np.array([-v[1],v[0]])/length
            center=mid+np.sign(mid@n)*n*math.sqrt(max(0.,.22**2-(length/2)**2))
            cx,cy=center+[.48,0.]
            role=int(cx<.15)
            tracks[role].append([.2*(j-5),cx,abs(cy),sign])
    pars=[]
    for vals in tracks:
        if len(vals)<2:pars.append([0.,.8,0.,.21,0.,0.]);continue
        t,px,py,side=np.array(vals).T
        tv=t-t.mean()
        dx,dy=(tv@px)/(tv@tv),(tv@py)/(tv@tv)
        pars.append([px.mean()-dx*t.mean(),py.mean()-dy*t.mean(),dx,-dy,side[-1],len(t)/6])
    p=np.array(pars)
    future=p[:,1]-.6*p[:,3]-.525
    terminal=p[:,1]-.8*p[:,3]-.525
    r=h[-1]
    # All times relative to the current scan. No privileged person IDs, velocities or pose.
    state=np.r_[future,terminal,p.ravel(),r[48],r[49],r[53:56],r[112:119]]
    assert np.isfinite(state).all() and state.shape==(28,)
    return state.tolist()
def preflight(g):
    assert x.read(S/'cold/RESULT.json')['status']=='PASS'
    for folder in [S/'physical',S/'cold/fresh']:retired(folder)
    reg=x.read(S/'REGISTRATION.json')
    split=x.read(S/'split_manifest.json')
    assert {k:len(v) for k,v in split.items()}==dict(TRAIN=32,CALIBRATION=20,DEVELOPMENT=12,HOLDOUT=8)
    assert len({f for group in split.values() for f in group})==72
    assert all(x.partition(f)==k for k,v in split.items() for f in v)
    bounds=cold.check_units(x.read(S/'FIELD_UNIT_MAP.json'))
    assert sha(S/'FIELD_UNIT_MAP.json')==reg['units']
    assert all(sha(x.ROOT/k)==v for k,v in reg['sources'].items())
    O.mkdir()
    D.mkdir()
    x.write(D/'inputs.json',pins([S/'cold/AUTH.json',S/'cold/RESULT.json',S/'REGISTRATION.json',S/'split_manifest.json',PROTO,Path(__file__).resolve()]))
    seen=set()
    obs={}
    records=[]
    for ep in sorted((S/'physical').glob('slot*/T1097*-B*')):
        g.check()
        z=x.read(ep/'DONE.json')
        name,b=z['name'],z['b']
        card=reg['cards'][name]
        f=card['layout']
        assert card['split']!='HOLDOUT' and f in split[card['split']] and name==f+'-V'+str(card['speed'])
        assert ep.name==name+'-B'+str(b) and (name,b) not in seen
        seen.add((name,b))
        files=pins([ep/a for a in ['decisions.jsonl','DONE.json','ticks.jsonl.gz']])
        dec=list(map(json.loads,(ep/'decisions.jsonl').read_text().splitlines()))
        for j in z['rows']:
            k=j['k']
            d=dec[k]
            frames=[v['frame'] for v in dec[k-5:k+1]]
            history=[r['packet'] for r in frames]
            times=[r['time'] for r in frames]
            steps=[r['step'] for r in frames]
            assert steps==list(range(k*100-500,k*100+1,100))
            cold.same(times,np.array(steps)*.002)
            assert times[-1]==j['time'] and all(t<=j['time'] for t in times)
            assert np.shape(history)==(6,120) and (np.asarray(history)>=bounds[0]).all() and (np.asarray(history)<=bounds[1]).all()
            a=d['command']['a']
            assert max(map(abs,a))<=1 and d['observation_hash']==x.digest(history) and d['action_hash']==x.digest(a)
            hz=j['horizons'][-1]
            y=j['r1']
            assert y['window_complete']==hz['full'] and y['y_collision']==hz['y']
            assert y['eligible_regression']==y['eligible_brier']==hz['full']
            assert hz['cause'] in (None,'front','rear') and ((hz['cause'] is not None)==(hz['y']==1))
            assert (hz['y'] is None)==(not hz['full'] and not y['collision'])
            obskey=d['observation_hash']
            if obskey not in obs:obs[obskey]=readout(history)
            label=dict(front_mm=y['c_f_mm'],rear_mm=y['c_r_mm'],cause=hz['cause'],y=hz['y'],full=hz['full'],
                       observed_steps=hz['n'],prior_below=hz['prior_below'],hit_step=hz['hit_step'],censored=hz['censored'],
                       rtg=j['rtg'],end=z['status'],end_step=z['steps'])
            r=dict(layout_family_id=f,split=card['split'],start_id=name,mirror_id=card['mirror'],speed_variant_id=card['speed'],
                   episode_id=ep.name,decision_index=k,decision_time_s=j['time'],sensor_times_s=times,sensor_steps=steps,
                   action_normalized=a,query=d['query'],branch=b,observation_hash=obskey,action_hash=d['action_hash'],
                   label_hash=x.digest(label),label=label,feature=obs[obskey],source=files,unit_sha=reg['units'],
                   eligible_regression=y['eligible_regression'],feature_version='six-scan-chord-v1')
            records.append(dict(**r,row_hash=x.digest(r)))
    assert len(seen)==1296 and len(records)==x.read(S/'cold/RESULT.json')['rows']
    valid,quarantine=x.canonical(records)
    for k,v in quarantine.items():x.write(D/(k+'.json'),v)
    assert len(valid)==len(records)
    records=sorted(records,key=lambda r:(r['start_id'],r['decision_index'],r['branch']))
    assert len({(r['observation_hash'],r['action_hash']) for r in records})==len(records)
    with (D/'manifest.jsonl').open('x') as fp:
        for r in records:fp.write(x.dumps(r)+'\n')
    sup=x.support(records)
    x.write(D/'support_contract.json',sup)
    x.write(D/'label_contract.json',dict(horizon_steps=300,interval='(t,t+0.6]',clock_Hz=500,rtg='native sum (decision, end], gamma=1',
           collision='first native event includes early positives',regression_and_brier='full 300 ticks only',early_no_event='censored',clearance_unit='mm'))
    x.write(D/'manifest_counts.json',dict(rows=len(records),episodes=len(seen),histories=len(obs),split={k:len(v) for k,v in split.items()},unopened=split['HOLDOUT']))
    import torch as t
    v=t.tensor([[.2,.4],[-.15,.7]],dtype=t.float64,requires_grad=True)
    z=.25*(1+v[:,0])**2-v[:,1]**2
    m=50*z
    sd=1+50*t.nn.functional.softplus(z)
    loss=(-z+10*t.relu((50-m+sd)/50)**2+5*z.sigmoid()).sum()
    grad=t.autograd.grad(loss,v)[0]
    assert t.isfinite(grad).all() and (grad!=0).all()
    x.write(D/'preflight_gradient.json',dict(test='synthetic action input only',gradient=grad.tolist(),parameters=0,optimizer_steps=0))
    x.write(D/'RESULT.json',dict(status='PASS_DATA_ONLY',rows=len(records),files=pins(sorted(D.iterdir())),resources=g.stats(),**x.BASE))
    print('Prepared',len(records),len(seen),len(obs),flush=True)
if __name__=='__main__':
    with x.locked():preflight(x.Guard())
