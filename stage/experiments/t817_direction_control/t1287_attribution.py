"""Frozen input attribution. Scoring labels are opened only in attribute() after the seal."""
from t1178_control import *
from t1240_response import extract
import numpy as np, math,itertools
SPEC={'D6':('registered','D6:T1109-F0011-W0-V0','B1',5),
      'N6':('squares','N6:T1109-F0006-W1-V0','B2',11)}
FACT=['lidar','bearing','range','speed','prev','memory']
class Model:
    def __init__(self,cold):
        self.cold=cold
        from t1178_engine import weights
        state=weights()
        if cold:
            self.net={k:np.asarray(x) for k,x in state.items()}
        else:
            import t965_policy as net,torch
            self.net=net.make(torch,state).eval().requires_grad_(False).cuda()
    def call(self,pairs):
        if self.cold:
            from t1093_gru import step
            w=[step(self.net,h,x) for x,h in pairs]
            return np.stack([z[0] for z in w]),np.asarray([z[1][0] for z in w],dtype='f4').astype(float)
        import torch as t
        def dev(z):return t.as_tensor(np.stack(z),device='cuda',dtype=t.float64)
        with t.no_grad():
            a,h=self.net(*map(dev,zip(*pairs)))
            return h.cpu().numpy(),a[:,0].tanh().float().double().cpu().numpy()
    def trace(self,seq):
        z=[];h=np.zeros(24)
        for x in seq:
            h0=h.copy()
            y,a=self.call([(x,h0)]);h=y[0]
            z.append(dict(packet=x.tolist(),hidden=h0.tolist(),drive=float(a[0])))
        return z
def features(src,meta,cold):
    if cold:import t1287_cold as m
    else:import t1287_main as m
    from t1184_wheel import wheel_contract
    from t1240_response import resource
    model,lim=m.vehicle();wheel_contract(model);aux=m.mj.MjData(model)
    net=Model(cold);traces={}
    for code,(field,key,arm,b) in SPEC.items():
        n,=[n for n in meta['groups'][field][key]['names'] if n.endswith('-'+arm)]
        k,f=src['tasks'][n];r=meta['arms'][n]
        with (ROOT/f/'decisions.jsonl').open('rb') as fd:seq,act,ids=extract(fd,k,cold)
        assert r['ids']==ids and k==6 and b in (5,11)
        rows=m.capture(seq,act,model,lim,aux,r['actions'],b)
        trace=net.trace(rows)
        assert all(trace[k+i]['drive']==r['actions'][i][0] for i in range(1,b))
        traces[code]=dict(name=n,k=k,beat=b,decision=k+b-1,step=(k+b-1)*100,trace=trace)
    assert sum(len(x['trace']) for x in traces.values())==28
    return traces
def mix_cold(a,b):
    rows=[]
    for mask in range(64):
        def take(j):return b if mask&(1<<j) else a
        v=take(0)[0].copy()
        direction=take(1)[0];dist=take(2)[0]
        v[49:51]=direction[49:51];v[48]=dist[48]
        p=complex(*direction[51:53]);q=complex(*dist[51:53])
        u=p*(abs(q)/abs(p))
        v[51:53]=[u.real,u.imag]
        v[53:57]=take(3)[0][53:57];v[117:119]=take(4)[0][117:119]
        rows.append((v,take(5)[1]))
    return rows
def mix_main(a,b):
    mask=(np.arange(64)[:,None]>>np.arange(6))&1
    x=np.stack((a[0],b[0]));h=np.stack((a[1],b[1]))
    r=x[mask[:,0]].copy()
    r[:,49:51]=x[mask[:,1],49:51];r[:,48]=x[mask[:,2],48]
    norm=np.linalg.norm(x[:,51:53],axis=1)
    r[:,51:53]=x[mask[:,1],51:53]*(norm[mask[:,2]]/norm[mask[:,1]])[:,None]
    r[:,53:57]=x[mask[:,3],53:57];r[:,117:119]=x[mask[:,4],117:119]
    return list(zip(r,h[mask[:,5]]))
def share(values,cold):
    if cold:
        sums=[[] for _ in FACT]
        for perm in itertools.permutations(range(6)):
            i=0
            for j in perm:
                n=i|(1<<j);sums[j].append(float(values[n]-values[i]));i=n
        phi=[math.fsum(v)/720 for v in sums]
    else:
        phi=[]
        for j in range(6):
            idx=[i for i in range(64) if not i&(1<<j)]
            w=np.array([1/(6*math.comb(5,i.bit_count())) for i in idx])
            phi.append(float(w@(values[np.asarray(idx)+(1<<j)]-values[idx])))
    assert abs(sum(phi)-values[-1]+values[0])<1e-12
    return phi
def contrast(net,a,b):
    def pair(w):return np.array(w['packet']),np.array(w['hidden'])
    entries=(mix_cold if net.cold else mix_main)(pair(a),pair(b))
    _,v=net.call(entries)
    assert v[0]==a['drive'] and v[-1]==b['drive']
    phi=share(v,net.cold)
    return dict(begin=float(v[0]),end=float(v[-1]),effect=float(v[-1]-v[0]),parts=phi,coalitions=v.tolist())
def attribute(out,src,fc,cold):
    assert (out/'SEAL.json').is_file() and not load(out/'SEAL.json')['labels_read']
    net=Model(cold);ans={}
    for code,f in fc['traces'].items():
        n=f['name'];k,path=src['tasks'][n];end=f['decision'];pred=f['trace']
        with (ROOT/path/'decisions.jsonl').open('rb') as fd:
            rows=[json.loads(z) for z in itertools.islice(fd,end+1)]
        assert len(rows)==len(pred)==end+1 and all(w['k']==i for i,w in enumerate(rows))
        actual=net.trace([np.asarray(w['frame']['packet'],float) for w in rows])
        for i,(x,y) in enumerate(zip(rows,actual,strict=True)):
            assert y['drive']==x['query'][0]
            if i>=end-1:
                assert x['query'][0]==x['command']['a'][0]
                assert np.array_equal(np.float32(y['packet'][117:119]),np.float32(rows[i-1]['command']['a']))
        p=contrast(net,*pred[-2:]);a=contrast(net,*actual[-2:]);z=contrast(net,actual[-1],pred[-1])
        phi=[v-u for v,u in zip(p['parts'],a['parts'])]
        err=p['effect']-a['effect']
        assert abs(math.fsum(phi)-err)<1e-10
        x=np.array(actual[-1]['packet']);v=np.array(pred[-1]['packet']);h=np.array(actual[-1]['hidden'])
        alt=np.tile(x,(48,1));alt[np.arange(48),np.arange(48)]=v[:48]
        _,one=net.call([(q,h) for q in alt]);one-=actual[-1]['drive']
        j=int(abs(one).argmax())
        ans[code]=dict(name=n,step=f['step'],pred=p,actual=a,level=z,delta=err,parts=phi,ray=j,
                true_m=float(6*x[j]),virtual_m=float(6*v[j]),ray_effect=float(one[j]),rays=one.tolist(),
                previous_level=pred[-2]['drive']-actual[-2]['drive'],actual_inputs=actual[-2:],
                dominant=bool(phi[0]*err>0 and abs(phi[0])>math.fsum(abs(x) for x in phi[1:])))
    return dict(targets=ans,passed=all(v['dominant'] for v in ans.values()),order=FACT)
