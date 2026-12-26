"""Batched double-precision CUDA decomposition in the step-600 basis."""
from t1191_inputs import *
from t1189_cuda import scan,rot,gpu,wrap
import torch as t
import gzip

def run():
    out=start('MAIN')
    assert (out/'INDEPENDENT.json').exists()
    ns,bank,info,files,cards,score,hist,geo,old=read(out,'MAIN')
    N=len(ns);col={n:i for i,n in enumerate(ns)}
    keys=sorted(old)
    ends=[]
    for k in keys:
        block,tile,side=k.split(':')
        x,y=divmod(int(tile),11)
        names=[block+'-B'+str(1000+44*x+2*y+22*(int(s)//2)+int(s)%2) for s in side]
        assert names==score[k][0]==hist['pairs'][k]['arms']
        ends.append([col[n] for n in names])
    idx=t.tensor(ends,device='cuda')
    assert idx.shape==(286,2) and idx.unique().numel()==N
    physical=np.empty((N,301,13));reward=np.zeros((N,300));fees=np.zeros(N)
    lengths=[];events=[];lines=decoded=0
    for i,n in enumerate(ns):
        if i%64==0:health()
        with gzip.open(files[n],'rt') as f:
            rows=[json.loads(line) for j,line in enumerate(f) if j>=599]
        h=len(rows)-1
        assert 0<h<=300 and [r['step'] for r in rows]==list(range(600,601+h))
        assert all(r['status']=='running' for r in rows[:-1]) and rows[-1]['status']!='running'
        event='none' if not rows[-1]['contact'] else ('rear' if 'real_circle_obs_1' in rows[-1]['contact'] else 'front')
        assert event==hist['arms'][n]['event'] and h==geo[n]['steps']==hist['arms'][n]['T']-100
        events.append(event)
        lengths.append(h);lines+=600+h;decoded+=h+1
        physical[i,:h+1]=[r['qpos'][:13] for r in rows]
        physical[i,h+1:]=physical[i,h]
        reward[i,:h]=[r['terms'][0] for r in rows[1:]]
        fees[i]=np.sum([r['terms'][5] for r in rows[1:]])
        assert fees[i]==(-12. if event!='none' else 0.)
    assert (lines,decoded,sum(lengths))==(482808,140180,139608)
    T=t.tensor(lengths,device='cuda')
    L=t.tensor([info[n]['stop']-100 for n in ns],device='cuda')
    assert L.tolist()==[hist['arms'][n]['version'][1]['L']-100 for n in ns]
    I=t.arange(N,device='cuda')
    common=t.zeros_like(T);common[idx]=T[idx].amin(1,keepdim=True).expand_as(idx)
    raw=gpu(physical);allp=gpu(bank);p=allp[:,100:]
    ar,A,_,da,step,a,W,S,_=scan(raw)
    ap,B,_,db,move,b,P,F,_=scan(p)
    mask=t.arange(300,device='cuda')[None,:]<T[:,None]
    assert step.norm(dim=-1)[mask].max().item()<.02 and move.norm(dim=-1).max().item()<.02
    residual=[]
    def check(v):
        e=v.abs().max().item();assert e<=1e-9,e
        residual.append(e)
    def accumulate(v):
        return t.cat((t.zeros_like(v[:,:1]),v.cumsum(dim=1)),1)
    z=accumulate(step);y=accumulate(move)
    a0,x0,y0,z0=allp[:,0,3:7].T
    base=t.atan2(2*(a0*z0+x0*y0),1-2*(y0*y0+z0*z0))
    f0=gpu([info[n]['goal'] for n in ns])
    gp=rot(-ap,rot(base,f0)-(p[:,0,:2]-allp[:,0,:2]))
    g=rot(-ar,gpu([cards[n.split('-B')[0]]['goal'] for n in ns])-raw[:,0,:2])
    vr=g[:,None]-z;vp=gp[:,None]-y
    dr=vr.norm(dim=2);dp=vp.norm(dim=2)
    sec=(vr+vp)/(dr+dp)[:,:,None]
    wheels=t.cat((P[:,:,2:]-W[:,:,2:],S[:,:,2:]-F[:,:,2:]),2)
    theta=wheels*gpu([-1.,1.,-1.,1.])/.54
    check((theta.sum(2)-db+da)[mask]);check((.5*wheels.sum(2)-b[:,:,0]+a[:,:,0])[mask])
    lag=accumulate(theta)[:,:-1]
    diff=wrap(B-A)
    check((lag.sum(2)-diff)[mask])
    cs=.5*t.stack((A.cos()+B.cos(),A.sin()+B.sin()),2)
    lon=.5*cs[:,:,None,:]*wheels[:,:,:,None]
    lat=t.stack((-cs[:,:,1],cs[:,:,0]),2)*(b-a)[:,:,1:2]
    avg=(a+b)*.5
    half=A+.5*diff
    perp=rot(half,t.stack((-avg[:,:,1],avg[:,:,0]),2))
    rate=perp*t.sinc(diff/(2*np.pi))[:,:,None]
    turning=rate[:,:,None,:]*lag[:,:,:,None]
    check((turning.sum(2)-rot(B,avg)+rot(A,avg))[mask])
    components=t.cat((lon,lat[:,:,None,:],turning),2)
    check((components.sum(2)-move+step)[mask])
    accum=accumulate(components);truth=accumulate(gpu(reward))
    def part(l,r):
        dd=accum[I,r]-accum[I,l]
        terms=80*t.bmm(dd,sec[I,r,:,None]).squeeze(2)
        shift=80*(sec[I,r]-sec[I,l])
        inherited=((y[I,l]-z[I,l])*shift).sum(1)
        target=((g-gp)*shift).sum(1)
        real=truth[I,r]-truth[I,l]
        other=80*(dr[I,l]-dr[I,r])-real
        est=80*(dp[I,l]-dp[I,r])
        v=t.cat((terms,t.stack((inherited,target,other,est,real),1)),1)
        check(v[:,:12].sum(1)-est+real)
        return v
    start0=t.zeros_like(T);first=T.clamp_max(100)
    ranges=[(start0,first),(first,T),(start0,common),(common,T)]
    ranges.extend((T.clamp_max(j),T.clamp_max(j+50)) for j in range(0,300,50))
    values=t.stack([part(l,r) for l,r in ranges],1)
    avail=t.stack([r>l for l,r in ranges],1)
    for j in [0,1]:
        w=values[:,j]
        actual=t.stack((w[:,12],w[:,12]-w[:,13],w[:,:4].sum(1),w[:,4],w[:,5:9].sum(1),
                        w[:,9],w[:,10],w[:,11]),1)
        reference=gpu([(geo[n]['motion'][0][j][:8] or [0.]*8) for n in ns])
        check(actual-reference)
    H=80*(f0.norm(dim=1)-dp[:,0])
    P0=80*(dp[:,0]-dp[I,L]);K0=80*(dp[:,0]-dp[I,T])
    D=80*(dp[I,T]-dp[I,L])
    real=truth[I,T]
    check(t.stack((H,P0,K0),1)-gpu([hist['arms'][n]['version'][1]['gains'][:3] for n in ns]))
    check(t.stack((H,H+P0,real),1)-gpu([[info[n]['first'],info[n]['progress'],hist['arms'][n]['actual'][1]] for n in ns]))
    for l,r in [(0,2),(2,4),(4,10)]:
        check(values[:,l:r,12:].sum(1)-t.stack((K0,real),1))
    totals=t.stack((H,gpu([hist['arms'][n]['actual'][0] for n in ns]),real,K0,P0,D,gpu(fees),
                    gpu([info[n]['collision'] for n in ns])),1)
    arms={}
    seen=avail.tolist()
    for i,(n,steps,vs,row) in enumerate(zip(ns,t.stack((T,L,common),1).tolist(),values.tolist(),totals.tolist(),strict=True)):
        arms[n]=dict(steps=steps,event=events[i],parts=[v if ok else [] for v,ok in zip(vs,seen[i])],totals=row)
    h,h0,c,k0,pc,d,fee,warn=(totals[idx[:,1]]-totals[idx[:,0]]).T
    prior=gpu([score[k][1] for k in keys])
    y,q=prior[:,0],prior[:,7]
    H=h-h0;Cerr=pc-c;K=k0-c
    O=q-y-Cerr-H
    check(O-(prior[:,7]-prior[:,6]-prior[:,0]+prior[:,3]))
    check(t.stack((fee,warn,Cerr),1)-gpu([[score[k][4][5],score[k][2][5],score[k][3][1]-hist['pairs'][k]['version'][1][9]] for k in keys]))
    check(Cerr-K-d)
    vals=t.stack((y,q,H,Cerr,O,K,d,c,fee,warn,prior[:,8]),1)
    keep=[0,1,2,3,4,5,8,9]
    check(vals[:,:5]-gpu([old[k][0] for k in keys]))
    check(vals[:,:8]-gpu([hist['pairs'][k]['version'][1] for k in keys])[:,keep])
    pairs={k:dict(arms=[ns[i] for i in ids],values=v) for k,ids,v in zip(keys,ends,vals.tolist())}
    blocks=sorted(hist['inter']);mapping={k:i for i,k in enumerate(keys)}
    both=vals[[mapping[k+':23'] for k in blocks]]-vals[[mapping[k+':01'] for k in blocks]]
    check(both[:,:8]-gpu([hist['inter'][k][1] for k in blocks])[:,keep])
    finish(out,'MAIN','CUDA_RETURN_ACCOUNTING',device=t.cuda.get_device_name(),
        findings=dict(arms=arms,pairs=pairs,inter=dict(zip(blocks,both.tolist())),
                      log_rows=lines,decoded=decoded,closure=max(residual)))
if __name__=='__main__':run()
