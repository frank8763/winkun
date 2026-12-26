"""No-fit, within-layout paired decomposition of the two sealed ordered heads."""
import itertools, math
import numpy as np

OBS = ('past','now','body','actions')
MODELS = ('mean','history')
EDGES = ((0,2),(1,3),(0,1),(2,3))
SHAPES = ((32,59),(32,),(72,32),(72,24),(72,),(72,),(16,77),(16,),(1,16),(1,))

def unpack(v):
    out=[];start=0
    for shape in SHAPES:
        end=start+math.prod(shape)
        out.append(np.array(v[start:end],dtype=np.float64).reshape(shape))
        start=end
    assert start==len(v)==7361
    return out

def original(rows,edges):
    # Vectorized masks use the fast endpoint for an entire feature group at once.
    raw=np.stack([r['x'] for r in rows]).astype(np.float64)
    x=np.concatenate([1.-raw[:,:,:48],raw[:,:,48:57],raw[:,:,117:119]],axis=-1)
    act=np.array([r['a'] for r in rows],dtype=np.float64)
    costs=np.array([r['cost'] for r in rows],dtype=np.float64)
    slow,fast=edges.T
    masks=np.arange(16)[None,:,None,None]
    def mixed(data,bit):
        return np.where(masks&bit,data[fast,None],data[slow,None])
    scans=np.concatenate([mixed(x[:,:5,:48],1),mixed(x[:,5:,:48],2)],axis=2)
    return np.concatenate([scans,mixed(x[:,:,48:],4)],axis=3),mixed(act,8),costs[edges]

def alternate(rows,edges):
    # Reconstruct from each raw endpoint and mask separately.
    x=[];a=[];costs=[]
    for i,j in edges:
        variants=[];commands=[]
        for mask in range(16):
            history=rows[j if mask&1 else i]['x']
            current=rows[j if mask&2 else i]['x']
            state=rows[j if mask&4 else i]['x']
            seq=[]
            for t in range(6):
                source=history if t!=5 else current
                seq.append([1.-float(z) for z in source[t,:48]]+
                           list(state[t,48:57])+list(state[t,117:119]))
            variants.append(seq)
            commands.append(rows[j if mask&8 else i]['a'])
        x.append(variants);a.append(commands);costs.append([rows[i]['cost'],rows[j]['cost']])
    return tuple(np.asarray(v,dtype=np.float64) for v in (x,a,costs))

def analytic(params,x,actions):
    w,b,wi,wh,bi,bh,f,g,u,v=params
    sig=lambda x:1./(1.+np.exp(-x))
    z=np.tanh(x@w.T+b)
    state=np.zeros((len(x),24))
    track=[]
    for k in range(6):
        ir,iz,ic=np.split(z[:,k]@wi.T+bi,3,axis=-1)
        hr,hz,hc=np.split(state@wh.T+bh,3,axis=-1)
        candidate=np.tanh(ic+sig(ir+hr)*hc)
        state=candidate+sig(iz+hz)*(state-candidate)
        track.append(state)
    est=[]
    for a in actions.transpose(1,0,2):
        d,s=np.split(a,2,axis=1)
        feat=np.hstack([state,a,state*d,state*s,d*d,d*s,s*s])
        est.append(sig(np.tanh(feat@f.T+g)@u.T+v))
    return z[:,:5],track[4],state,np.hstack(est)

def rebuild(params,x,actions,device):
    import torch as T
    with T.no_grad(),T.random.fork_rng(devices=[]):
        mods=[T.nn.Linear(59,32),T.nn.GRUCell(32,24),T.nn.Linear(77,16),T.nn.Linear(16,1)]
        enc,cell,ff,end=[m.double().to(device) for m in mods]
        for par,val in zip((p for m in mods for p in m.parameters()),params,strict=True):
            par.copy_(T.tensor(val,device=device))
        frames=T.from_numpy(x).to(device)
        a=T.from_numpy(actions).to(device)
        z=enc(frames).tanh()
        trace=[];h=None
        for packet in z.unbind(1):
            h=cell(packet,h);trace.append(h)
        d,s=a.chunk(2,-1);mem=h.unsqueeze(1).expand(-1,2,-1)
        features=T.cat([mem,a,mem*d,mem*s,d.square(),d*s,s.square()],-1)
        scores=end(ff(features).tanh()).sigmoid().squeeze(-1)
        return tuple(val.cpu().numpy() for val in (z[:,:5],trace[-2],h,scores))

def attribute(delta,cold):
    n=len(delta)
    result=np.zeros((n,4))
    if cold:
        for bit in range(4):
            for mask in range(16):
                if mask & (1<<bit):continue
                k=mask.bit_count()
                coefficient=math.factorial(k)*math.factorial(3-k)/math.factorial(4)
                result[:,bit]+=coefficient*(delta[:,mask|(1<<bit)]-delta[:,mask])/2
    else:
        for order in itertools.permutations(range(4)):
            mask=0
            for pos in order:
                target=mask+(1<<pos)
                result[:,pos]+=(delta[:,target]-delta[:,mask])/48
                mask=target
    np.testing.assert_allclose(result.sum(1),(delta[:,15]-delta[:,0])/2,atol=1.e-12,rtol=0)
    return result

def rms(x):
    return math.sqrt(math.fsum(float(t)**2 for t in x)/len(x)) if len(x) else None

def aggregate(items):
    out={}
    for name,subset in [('all',items),('reverse',[r for r in items if r['category']=='reverse']),
                        ('front',[r for r in items if r['category']=='reverse' and r['front']]),
                        ('rear',[r for r in items if r['category']=='reverse' and not r['front']]),
                        ('same',[r for r in items if r['category']=='same']),
                        ('weak',[r for r in items if r['category']=='weak'])]:
        z=dict(n=len(subset),layouts=len(set(row['edge']//4 for row in subset)))
        if subset:
            for key in ['truth','pred','low','high','laser','encoded','gru08','gru10',*OBS]:
                z[key]=rms([r[key] for r in subset])
            z['past_aligned']=sum(abs(r['past'])>1.e-12 and r['past']*r['truth']>0 for r in subset)
            z['laser_changed']=sum(r['laser']>1.e-12 for r in subset)
            z['gru_changed']=sum(r['gru10']>1.e-12 for r in subset)
            z['retention']=z['gru10']/z['gru08'] if z['gru08'] else None
            z['fraction']=z['past']/z['truth'] if z['truth'] else None
            z['cancel_ratio']=z['pred']/(z['low']+z['high']) if z['low']+z['high'] else None
        out[name]=z
    return out

def run(rows,p,cold,check,device):
    assert len(rows)==192 and len(p['final'])==36
    summary={};raw={}
    if cold:
        import torch as T
        T.set_num_threads(1);T.use_deterministic_algorithms(True)
    for name in MODELS:
        records=[]
        idx=p['models'].index(name)
        for f in range(6):
            check()
            test=p['folds'][f]['test']
            assert test==[j for j in range(192) if (j//4)%6==f]
            family_ids=list(range(f,48,6))
            if cold:
                edges=np.asarray([[group*4+j,group*4+k] for group in family_ids
                                  for j,k in [(0,2),(1,3),(0,1),(2,3)]])
            else:
                edges=np.asarray(test).reshape(-1,4)[:,np.asarray(EDGES)].reshape(-1,2)
            x,a,c=(alternate if cold else original)(rows,edges)
            assert x.shape==(32,16,6,59) and a.shape==(32,16,2,2)
            flat=p['final'][6*f+idx]
            weights=unpack(flat)
            inputs=(weights,x.reshape(-1,6,59),a.reshape(-1,2,2))
            outputs=rebuild(*inputs,device) if cold else analytic(*inputs)
            encoded,h4,h5,risk=[z.reshape(32,16,-1) for z in outputs]
            np.testing.assert_allclose(risk[:,[0,15]],np.asarray(p['endpoints'][idx])[edges],atol=1.e-9,rtol=0)
            delta=risk[:,:,0]-risk[:,:,1]
            np.testing.assert_allclose(delta[:,[0,15]],np.asarray(p['prediction'][p['arms'].index(name)])[edges],atol=1.e-9,rtol=0)
            terms=attribute(delta,cold)
            truth=c[:,:,0]-c[:,:,1]
            for j,(i,k) in enumerate(edges.tolist()):
                edge=(i//4)*4+j%4
                assert (i%4,k%4)==EDGES[j%4]
                category='reverse' if edge in p['coverage']['reverse_edges'] else 'same' if edge in p['coverage']['same_edges'] else 'weak'
                def distance(v):
                    return rms((v[j,1]-v[j,0]).ravel())
                out=dict(edge=edge,keys=[i,k],front=j%4<2,category=category,
                         truth=float((truth[j,1]-truth[j,0])/2),pred=float((delta[j,15]-delta[j,0])/2),
                         low=float((risk[j,15,0]-risk[j,0,0])/2),high=float((risk[j,15,1]-risk[j,0,1])/2),
                         laser=distance(x[:,:,:5,:48]),encoded=distance(encoded),gru08=distance(h4),gru10=distance(h5),
                         outcomes=risk[j].tolist(),**dict(zip(OBS,terms[j].tolist())))
                assert abs(out['pred']-out['low']+out['high'])<1.e-12
                records.append(out)
            check()
        records.sort(key=lambda r:r['edge'])
        assert [r['edge'] for r in records]==list(range(192))
        summary[name]=aggregate(records)
        raw[name]=records
    z=summary['history']['reverse']
    if 2*z['laser_changed']<z['n']:decision='check_sensor'
    elif z['gru_changed'] and z['fraction']<.1:decision='early_motion_readout'
    else:decision='inspect_offset_and_cancellation'
    return dict(rows=raw,summary=summary,decision=decision,sequences=6144,outputs=12288,actor_updates=0,physics=0,fit=0)

def compare(a,b):
    worst=0.
    def verify(x,y):
        nonlocal worst
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:verify(x[k],y[k])
        elif isinstance(x,list):
            assert len(x)==len(y)
            for z,w in zip(x,y,strict=True):verify(z,w)
        elif type(x) is float:
            error=abs(x-y)
            assert error<=1.e-9,(x,y)
            worst=max(worst,error)
        else:assert x==y
    verify(a,b)
    return worst
