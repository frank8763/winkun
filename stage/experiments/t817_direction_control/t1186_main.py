"""CUDA batch reduction. Stage-local sealed paths only, no inference or rollout."""
from t1178_control import *
import gzip
import numpy as np
import torch as t

def gpu(x):
    return t.from_numpy(np.array(x,dtype=np.float64,copy=True)).to('cuda')

def describe(v):
    n=v.shape[0]
    y,q,h,c,o,k,f,a,d,truth=v.T
    z=t.stack((h,c,o,k,f,a,d),1)
    sums=t.cat((z.square().sum(0),2*t.stack((f*a,f*d,a*d)).sum(1)))
    assert abs((sums[1]-sums[4:].sum()).item())<=1e-9
    def s(x):return x.sign()*(x.abs()>1e-10)
    hit=t.stack([s(y)!=s(q),f.abs()<k.abs(),s(truth+k)*s(truth)>0,s(truth+f)*s(truth)>0]).sum(1)
    largest=t.bincount(z[:,:3].abs().argmax(1),minlength=3)
    return [n,t.cat([hit,largest]).tolist(),sums.tolist()]

def spin(p):
    return p[:,:,[8,10,11,12]].diff(dim=1)*500

def moments(e,mask):
    n=mask.sum(1,keepdim=True).clamp_min(1)
    err=e*mask[:,:,None]
    avg=(err.sum(1)/n).square().mean(1)
    power=err.square().sum((1,2))/(4*n[:,0])
    return t.stack((power,avg,power-avg),1)

def ranges(q,info,names):
    w,x,y,z=q[:,0,3:7].T
    yaw=t.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    c,s=yaw.cos(),yaw.sin()
    rot=t.stack([c,-s,s,c],dim=1).view(-1,2,2)
    rel=q[:,:,:2]-q[:,0:1,:2]
    assert rel.diff(dim=1).norm(dim=2).max().item()<.02
    return (gpu([info[n]['goal'] for n in names])[:,None,:]-t.bmm(rel,rot)).norm(dim=2)

def run():
    out=start('MAIN')
    folders=[R/'t1181_visible_state',R/'t1184_wheel_constraint']
    files={f.parent.name:f for f in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    names=sorted(files);N=len(names);assert N==572
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60 for n in names)
    meta={};path={}
    for k in [6,5]:
        for v,folder in enumerate(folders):
            block=load(folder/f'MAIN{k}.json')
            verify(block['arrays'])
            m=block['findings'];assert list(m)==names
            meta[v,k]=m
            p=gpu(np.load(folder/f'MAIN{k}.npy',allow_pickle=False))
            assert p.is_cuda and p.shape==(N,901-k*100,13)
            path[v,k]=p
        for n in names:
            u,r=[meta[v,k][n] for v in range(2)]
            assert (u['actions'][0],u['goal'],u['input'])==(r['actions'][0],r['goal'],r['input'])
        assert t.equal(path[0,k][:,0],path[1,k][:,0])
    health()
    before=load(R/'t1182_visible_score/MAIN.json')['findings']
    after=load(R/'t1185_wheel_score/MAIN.json')['findings']
    wheels=after['wheels']
    assert all(meta[0,k][n]['input'][0]==wheels[n][str(k)][0] for k in [5,6] for n in names)
    # All observation and path contracts above precede the label suffix read.
    physical=np.zeros((N,401,13));terms=np.zeros((N,400));horizon=[];events=[];count=0
    for i,n in enumerate(names):
        if i%32==0:health()
        with gzip.open(files[n],'rb') as fh:
            ticks=[json.loads(v) for j,v in enumerate(fh) if j>=499]
        T=len(ticks)-1
        assert 100<T<=400 and [u['step'] for u in ticks]==list(range(500,501+T))
        event='none' if not ticks[-1]['contact'] else ('rear' if 'real_circle_obs_1' in ticks[-1]['contact'] else 'front')
        assert before['rows'][n][:2]==after['rows'][n][:2]==[500+T,event]
        physical[i,:T+1]=[u['qpos'][:13] for u in ticks]
        terms[i,:T]=[u['terms'][0] for u in ticks[1:]]
        events.append(event);horizon.append(T);count+=500+T
    assert count==482808
    a=gpu(terms);actual=t.stack([a[:,:100].sum(1),a[:,100:].sum(1)],1)
    target=spin(gpu(physical))
    step=t.arange(1,401,device='cuda')
    T=t.tensor(horizon,device='cuda')
    prefix=(step[None,:]<T[:,None])
    omega={k:gpu([[wheels[n][str(k)][i][0] for i in (1,2,3)] for n in names]) for k in [5,6]}
    assert (omega[6][:,0]-target[:,99]).abs().max().item()<1e-9
    hashes=[meta[0,5][n]['input'][0] for n in names]
    arms={n:dict(hist=hashes[i],event=events[i],T=horizon[i],actual=vals,version=[]) for i,(n,vals) in enumerate(zip(names,actual.tolist()))}
    profiles=[];powers=[];shifts=[]
    for v,score in enumerate((before,after)):
        health()
        px,py=path[v,5],path[v,6]
        dx=spin(px)-target;dy=spin(py)-target[:,100:]
        assert (dx[:,99]-gpu([wheels[n]['next'][1+v] for n in names])+omega[6][:,0]).abs().max().item()<1e-9
        def at(k):return (omega[k][:,v+1]-omega[k][:,0]).square().mean(1,keepdim=True)
        e=dx[:,99].square().mean(1,keepdim=True)
        powers.append(e[:,0])
        measures=[at(5),moments(dx,prefix&(step<=100)),moments(dx,prefix&(step>90)&(step<=100)),
            e,at(6),moments(dx,prefix&(step>100)),moments(dy,prefix[:,100:])]
        energy=[z.tolist() for z in measures]
        L=t.tensor([score['plans'][n][0] for n in names],device='cuda',dtype=t.int64)
        assert 100<L.min().item() and L.max().item()<=400
        shifts.append(L!=T)
        g=ranges(px,meta[v,5],names);f=ranges(py,meta[v,6],names)
        j=t.arange(N,device='cuda')
        gains=80*t.stack((g[:,0]-g[:,100],g[:,100]-g[j,L],g[:,100]-g[j,T],f[:,0]-f[j,T-100]),dim=1)
        prior=gpu([[score['plans'][n][3],score['plans'][n][2][0]] for n in names])
        assert (gains[:,:2].cumsum(1)-prior).abs().max().item()<1e-9
        profiles.append(gains)
        for i,(n,end,values,length) in enumerate(zip(names,dx[:,99].tolist(),gains.tolist(),L.tolist())):
            y=score['rows'][n][2]['6']
            pieces=[z[i] for z in energy]
            if horizon[i]==101:pieces[5:]=[[],[]]
            arms[n]['version'].append(dict(L=length,energy=pieces,end=end,gains=values,rear=[y['first'][1],y['last'][1]]))
    # Stable sort of full names as the secondary key.
    order=t.argsort(powers[1],descending=True,stable=True).tolist()
    rank=[names[i] for i in order]
    marked=t.zeros(N,dtype=t.bool,device='cuda');marked[order[:58]]=True
    cols={n:i for i,n in enumerate(names)}
    keys=sorted(k for k in before['pairs'] if k.split(':')[-1] in ('01','23'))
    endpoints=[]
    for k in keys:
        block,tile,sides=k.split(':')
        a,b=divmod(int(tile),11)
        ns=[block+'-B'+str(1000+44*a+2*b+22*(int(s)//2)+int(s)%2) for s in sides]
        assert ns==before['pairs'][k][0]==after['pairs'][k][0]
        assert arms[ns[0]]['hist']==arms[ns[1]]['hist']
        endpoints.append([cols[n] for n in ns])
    ab=t.tensor(endpoints,device='cuda')
    assert ab.shape==(286,2) and ab.unique().numel()==N
    def diff(v):return v[ab[:,1]]-v[ab[:,0]]
    h,c=diff(actual).T
    assert (diff(actual)-gpu([after['segments'][k][0][:2] for k in keys])).abs().max().item()<1e-9
    res=[]
    for v,score in enumerate((before,after)):
        H,L5,T5,T6=diff(profiles[v]).T
        val=gpu([score['pairs'][k][1] for k in keys])
        assert (L5-gpu([score['pairs'][k][3][1] for k in keys])).abs().max().item()<1e-9
        K=T5-c;F=T6-c;A=K-F;D=L5-T5
        C_err=L5-c;H_err=H-h
        O=val[:,7]-val[:,0]-C_err-H_err
        assert (O-(val[:,7]-val[:,6]-val[:,0]+val[:,3])).abs().max().item()<1e-9
        res.append(t.stack([val[:,0],val[:,7],H_err,C_err,O,K,F,A,D,c],1))
    combined=t.stack(res,dim=1)
    totals=t.stack(powers,1)[ab].sum(1)
    late=t.stack(shifts,dim=1)[ab].any(2).any(1)
    tail=marked[ab].any(1)
    pairs={}
    for k,ii,ending,hit,off,items in zip(keys,endpoints,totals.tolist(),tail.tolist(),late.tolist(),combined.tolist()):
        pairs[k]=dict(arms=[names[j] for j in ii],hist=hashes[ii[0]],endpoint=ending,tail=hit,late=off,version=items)
    base=sorted({k[:-3] for k in keys});assert len(base)==143
    idx={key:i for i,key in enumerate(keys)}
    assert all(pairs[g+':01']['hist']==pairs[g+':23']['hist'] for g in base)
    interaction=combined[[idx[g+':23'] for g in base]]-combined[[idx[g+':01'] for g in base]]
    hist={}
    for digest in sorted(set(hashes)):
        ii=[j for j,x in enumerate(hashes) if x==digest]
        jj=[j for j,k in enumerate(keys) if pairs[k]['hist']==digest]
        w=omega[5][ii]
        spread=w.amax(0)-w.amin(0);assert spread.max().item()<1e-9
        stats=[]
        for flag in (False,True):
            selected=combined[jj][tail[jj]==flag]
            stats.append([describe(selected[:,v,:]) for v in (0,1)])
        hist[digest]=dict(arms=[names[j] for j in ii],pairs=[keys[j] for j in jj],
            spread=spread.tolist(),tail=sorted(set(rank[:58])&{names[j] for j in ii}),stats=stats)
    assert len(hist)==72
    finish(out,'MAIN','CUDA_WHEEL_ATTRIBUTION',device=t.cuda.get_device_name(),physics=0,policy_queries=0,
        findings=dict(ticks=count,arms=arms,pairs=pairs,inter=dict(zip(base,interaction.tolist())),
            history=hist,rank=rank,stats=[describe(v) for v in res]))
if __name__=='__main__':run()
