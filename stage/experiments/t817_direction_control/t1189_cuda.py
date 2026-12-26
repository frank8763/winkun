"""Independent real-matrix implementation. Deltas, masks, contrasts and attribution use CUDA fp64."""
from t1189_boundary import *
import gzip,torch as t
def gpu(a):return t.as_tensor(a,dtype=t.float64,device='cuda')
def rot(a,v):
    c,s=a.cos(),a.sin()
    return t.stack((c*v[...,0]-s*v[...,1],s*v[...,0]+c*v[...,1]),-1)
def wrap(x):return t.atan2(x.sin(),x.cos())
def scan(q):
    a,x,y,z=q[:,:,3:7].unbind(2)
    yaw=t.atan2(2*(a*z+x*y),1-2*(y.square()+z.square()))
    psi=wrap(yaw-yaw[:,:1])
    phi=psi[:,:-1];inc=wrap(psi.diff(dim=1))
    step=q[:,:,:2].diff(dim=1)
    planar=rot(-yaw[:,:1],step)
    body=rot(-yaw[:,:-1],step)
    d=q[:,:,[8,10,11,12]].diff(dim=1)
    assert d.abs().max().item()<np.pi
    w=.12*wrap(d)
    location=gpu([[.30,.27],[.30,-.27],[-.30,.27],[-.30,-.27]])
    dw=inc.unsqueeze(-1)
    vx=body[:,:,0:1]-dw*location[:,1]
    vy=body[:,:,1:2]+dw*location[:,0]
    delta=t.cat((q[:,:-1,[7,9]],t.zeros_like(vx[:,:,:2])),2)
    u=vx*delta.cos()+vy*delta.sin()
    return yaw[:,0],phi,psi[:,1:],inc,planar,body,w,w-u,u
def parse(a,b):
    _,fa,pa,wa,da,la,ra,sa,ua=a
    _,fb,pb,wb,db,lb,rb,sb,ub=b
    local=la-lb;world=rot(-fa,da-db);pose=rot(fb-fa,lb)-lb
    w=ra-rb;s=sa-sb;u=ua-ub
    means=gpu([[.5,0,.5,0],[0,.5,0,.5],[.5,.5,0,0],[0,0,.5,.5]])
    rows=gpu([[.5,.5],[-1/.54,1/.54]])
    f=w[:,:,2:]@rows.T;g=-s[:,:,2:]@rows.T
    angle=wa-wb
    errors=[local-world-pose,w-s-u,f[:,:,0]+g[:,:,0]-local[:,:,0],f[:,:,1]+g[:,:,1]-angle,
            wrap(pa-pb)-angle.cumsum(1)]
    measures=t.stack([x.abs().max() for x in errors])
    assert measures.max().item()<1e-9
    rhs=t.stack((f[:,:,0],g[:,:,0],f[:,:,1],g[:,:,1]),-1)
    table=t.cat((local,world,pose,angle[:,:,None].expand(-1,-1,2),w,s,u,w@means.T,s@means.T,
                 u@means.T,rhs,da-db,u[:,:,:2]-u[:,:,2:]),2)
    assert table.shape==(572,100,40)
    return table,measures
def project(a,b,table,goal,forecast,observed):
    _,fa,_,_,da,la,*_=a
    _,fb,_,_,db,lb,*_=b
    u=goal-da.sum(1);v=forecast-db.sum(1)
    def norm(x):return x.norm(dim=-1)
    rate=(u+v)/(norm(u)+norm(v))[:,None]
    f=rot(-fa,rate[:,None,:])
    yaw_shift=rot(fa,lb)-rot(fb,lb)
    hit=-80*t.stack([f[:,:,0]*table[:,:,32],f[:,:,0]*table[:,:,33],f[:,:,1]*table[:,:,1],
                      (rate[:,None,:]*yaw_shift).sum(2)],-1)
    goal_term=80*(norm(forecast)-norm(goal)+((goal-forecast)*rate).sum(1))
    log_term=80*(norm(goal)-norm(u))-observed
    components=t.cat((hit.reshape(572,2,50,4).sum(2).flatten(1),goal_term[:,None],log_term[:,None]),1)
    assert (components.sum(1)-80*(norm(forecast)-norm(v))+observed).abs().max().item()<=1e-9
    return components
def run():
    out=start('MAIN')
    pp,meta,ns,members,original,prior,cards,files=inputs(out,'MAIN')
    bank=np.zeros((572,201,13));gain=np.zeros(572);length=[];lines=decoded=0
    for i,n in enumerate(ns):
        if i%64==0:health()
        with gzip.open(files[n],'rt') as fp:
            for j,row in enumerate(fp):
                if j<499 or j>=700:continue
                x=json.loads(row);assert j+1==x['step']
                bank[i,j-499]=x['qpos'][:13];decoded+=1
                if 500<=j<600:gain[i]+=x['terms'][0]
        lines+=j+1;length.append(j+1-600)
        assert j+1-500==original['arms'][n]['T'] and length[-1]>0
        if length[-1]<100:bank[i,101+length[-1]:]=bank[i,100+length[-1]]
    assert (lines,decoded)==(482808,114297)
    index={n:i for i,n in enumerate(ns)};results={};qs={};worst=gpu([0.]*5);mx=0.
    raw=gpu(bank)
    for k,j in [('5',0),('6',100)]:
        a=scan(raw[:,j:j+101]);b=scan(gpu(pp[k]));table,errors=parse(a,b)
        worst=t.maximum(worst,errors)
        if k=='5':
            goals=gpu([cards[n.split('-B')[0]]['goal'] for n in ns])
            target=rot(-a[0],goals-raw[:,0,:2])
            base=gpu([meta['5'][n]['goal'] for n in ns])
            parts=project(a,b,table,target,base,gpu(gain))
            pieces=dict(zip(ns,parts.tolist()))
        size=t.tensor(length,device='cuda').add(100-j).clamp_max(100)
        results[k]={}
        for kind,unit in members.items():
            keys=sorted(unit);idx=t.tensor([[index[n] for n in unit[key]] for key in keys],device='cuda')
            m=size[idx].min(1).values
            def contrast(y):
                if kind=='arms':return y[:,0]
                step=y[:,1::2]-y[:,::2]
                return step[:,0] if kind=='pairs' else step[:,1]-step[:,0]
            top=contrast(table[idx])
            total=t.arange(1,101,device='cuda')[None,:]
            valid=total<=m[:,None]
            a1=(top*(valid & (total<=50)).unsqueeze(-1)).sum(1)
            a2=(top*(valid & (total>50)).unsqueeze(-1)).sum(1)
            full=(top*valid.unsqueeze(-1)).sum(1)
            a2[:,7]=full[:,7]
            old=[prior[k][kind][z] for z in keys]
            assert [row[0] for row in old]==m.tolist()
            diff=(full[:,[36,37,7]]-gpu([row[1][:3] for row in old])).abs().max().item()
            mx=max(diff,mx);assert mx<=1e-9
            results[k][kind]={key:[L,r1,r2 if L>50 else [],r3] for key,L,r1,r2,r3 in
                              zip(keys,m.tolist(),a1.tolist(),a2.tolist(),full.tolist(),strict=True)}
            if k=='5' and kind=='pairs':
                values=gpu([original['pairs'][z]['version'][1][:5] for z in keys])
                delta=contrast(parts[idx])
                assert (delta.sum(1)-values[:,2]).abs().max().item()<=1e-9
                assert (values[:,1]-values[:,0]-values[:,2:].sum(1)).abs().max().item()<=1e-9
                qs={name:[v,dt] for name,v,dt in zip(keys,values.tolist(),delta.tolist())}
    finish(out,'MAIN','CUDA_PLANAR_DECOMPOSITION',device=t.cuda.get_device_name(),physics=0,policy_queries=0,
        findings=dict(lines=lines,decoded=decoded,records=results,arms_Q=pieces,pair_Q=qs,
                      identity_max=worst.tolist(),endpoint_max=mx))
if __name__=='__main__':run()
