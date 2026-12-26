"""CUDA fp64 real matrices, masked time reductions and batched member contrasts."""
from t1190_inputs import *
from t1189_cuda import gpu,scan,wrap,rot
import gzip,torch as t

def parse(a,b,valid):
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
    measures=t.stack([x[valid].abs().max() for x in errors])
    assert measures.max().item()<1e-9
    rhs=t.stack((f[:,:,0],g[:,:,0],f[:,:,1],g[:,:,1]),-1)
    table=t.cat((local,world,pose,angle[:,:,None].expand(-1,-1,2),w,s,u,w@means.T,s@means.T,
                 u@means.T,rhs,da-db,u[:,:,:2]-u[:,:,2:]),2)
    assert table.shape==(572,200,40)
    return table,measures

def run():
    out=start('MAIN')
    assert (out/'INDEPENDENT.json').exists()
    ns,files,pred,commands,members,prev,geo,score=inputs(out,'MAIN')
    obs=np.zeros((572,201,13));obs[:,:,3]=1.
    executed=np.zeros((572,2,2));length=[];ends={};log_rows=decoded=0
    for i,n in enumerate(ns):
        if i%64==0:health()
        status=None;contact=None
        with gzip.open(files[n],'rt') as f:
            for j,line in enumerate(f):
                if j<699:continue
                r=json.loads(line);k=j-699;decoded+=1
                assert r['step']==j+1 and k<=200
                if k:assert status=='running' and not contact
                status=r['status'];contact=r['contact']
                obs[i,k]=r['qpos'][:13]
                if k:
                    h,offset=divmod(k-1,100)
                    if not offset:executed[i,h]=r['entered']
                    else:assert executed[i,h].tolist()==r['entered']
        end=j+1;log_rows+=end;L=max(0,end-700);length.append(L)
        a=geo[n];z=score[n]
        assert a['steps']+600==end==z[0] and a['event']==z[1]
        if end>=700:
            assert status!='running'
            assert (['front','rear'][int(contact[0][-1])] if contact else 'none')==z[1]
            obs[i,L+1:]=obs[i,L]
        x=z[2]['6'];whole=x['entire']
        cut=np.where(np.asarray(whole)<=a['steps'],whole,0).tolist()
        assert cut==x['first']==[w[0] for w in a['near'][2]]
        estimate=min(h or 300 for h in whole)
        rear=[a['near'][k][1][1][int(L>0)][4] for k in (0,2)]
        assert abs(rear[1]-x['last'][1])<=1e-9
        ends[n]=[end,z[1],status,900-end,[a['near'][0][k][0] for k in (0,1)],
                 cut,whole,estimate-a['steps'],*rear,prev[n][3][6] if end>=700 else None,None]
    assert (log_rows,decoded,sum(length))==(482808,83602,83083)
    size=t.tensor(length,device='cuda')
    time_ix=t.arange(1,201,device='cuda')[None,:]
    valid=time_ix<=size[:,None]
    table,errors=parse(scan(gpu(obs)),scan(gpu(pred)),valid)
    table=t.where(valid[:,:,None],table,0.)
    initial=gpu([prev[n][3][6] for n in ns])
    cumulative=initial[:,None]+table[:,:,6].cumsum(1)
    def sign(v):return t.sign(v)*(v.abs()>1e-10)
    flips=(sign(initial)[:,None]*sign(cumulative)<0)&valid
    switches=t.where(flips,time_ix+700,901).min(1).values.tolist()
    for n,j in zip(ns,switches):
        ends[n][-1]=j if j<901 else None
    good=size>0
    prior=gpu([[geo[n]['motion'][1][1][k] for k in (10,13)] for n,L in zip(ns,length) if L>0])
    tail=table[:,:,6].sum(1)
    mx=(t.stack((tail,initial+tail),dim=1)[good]+prior).abs().max().item()
    assert mx<=1e-9
    delta=gpu(executed)-gpu([commands[n] for n in ns])
    for j in (0,1):
        active=size>100*j
        ref=gpu([score[n][2]['6']['du'][j+1] for n,L in zip(ns,length) if L>100*j])
        assert (delta[active,j].abs()-ref).abs().max().item()<=1e-9
    index={n:i for i,n in enumerate(ns)}
    results={}
    for kind,unit in members.items():
        keys=sorted(unit)
        idx=t.tensor([[index[n] for n in unit[key]] for key in keys],device='cuda')
        m=size[idx].min(1).values
        def contrast(y):
            if kind=='arms':return y[:,0]
            pairs=y[:,1::2]-y[:,::2]
            return pairs[:,0] if kind=='pairs' else pairs[:,1]-pairs[:,0]
        vec=contrast(table[idx])
        vec=t.where((time_ix<=m[:,None])[:,:,None],vec,0.)
        parts=vec.reshape(len(keys),4,50,40).sum(2)
        parts[:,:,7]=parts[:,:,6].cumsum(1)
        grouped=t.cat((parts,vec.sum(1)[:,None,:]),1).tolist()
        actions=contrast(delta[idx]).tolist()
        result={}
        for key,L,row,u in zip(keys,m.tolist(),grouped,actions,strict=True):
            seg=[v if L>l else [] for l,v in zip([0,50,100,150,0],row)]
            result[key]=[L,seg,u[:(L+99)//100]]
        results[kind]=result
    finish(out,'MAIN','CUDA_MASKED_TAIL',device=t.cuda.get_device_name(),
        findings=dict(log_rows=log_rows,decoded=decoded,records=results,ends=ends,
                      identity_max=errors.tolist(),endpoint_max=mx))
if __name__=='__main__':run()
