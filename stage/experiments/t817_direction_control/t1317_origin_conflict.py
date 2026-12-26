"""TRAIN-only certificates of origin-wise compatibility. No policy evaluation."""
from t1178_control import *
from t1316_cone import cold
import numpy as np
import itertools,functools
B=R/'t1316_cone'
PRE='35bb5333829e18aac0ca9b5ed592bc251eb6b47cbbff116cdd226feefdf6c531'
ANCHOR='0e7bbbe041f76d4bcc659459e7e68dea5559c70575a94b1c749b4e997f95767f'
def freeze():
    pins={rel(B/'RECEIPT.sha256'):ANCHOR}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        pins.update({s[66:]:s[:64] for s in (B/f).read_text().splitlines()})
    verify(pins)
    reg=load(B/'REGISTRATION.json');c=load(B/'CLOSEOUT.json')
    assert c['registration']==sha(B/'REGISTRATION.json')
    ids=reg['retired']+[[x['pid'],x['ticks']] for x in map(load,[B/'REGISTRATION.json',B/'CLOSEOUT.json',*B.glob('*IDENTITY.json')])]
    return pins,ids,dict(parent=ANCHOR,masks=[1,254],levels=['people','joint'],full_only_by_reference=True)

def cpu_query(h,q,ii):
    # Targets include both signs of every axis, then one improvement test per origin.
    ans=cold(h,np.vstack([np.eye(4),-np.eye(4),q]))
    nonzero=any(x['positive'] for x in ans[:8])
    wins=[k for k,x in zip(ii,ans[8:],strict=True) if x['positive']]
    combined=None
    if len(wins)==len(ii):
        a=np.sum([x['vector'] for x in ans[8:]],axis=0)
        combined=(a/np.linalg.norm(a)).tolist()
    return dict(nonzero=nonzero,wins=wins,combined=combined,certs=ans)

def independent(names,rows):
    out={}
    for n in range(1,9):
        for members in itertools.combinations(range(8),n):
            if n==8:continue
            tag=['F%02d_'%i for i in members]
            sub=[k for k in names if k=='negative_G' or any(k.startswith(t) for t in tag)]
            h=np.array([rows[k] for k in sub]).reshape(-1,4)
            q=np.array([[-sum(rows[k][j] for k in (t+'front',t+'rear') if k in sub) for j in range(4)] for t in tag])
            m=sum(1<<i for i in members)
            out[str(m)]=cpu_query(h,q,list(members))
    return out

def cuda_lines(h):
    import torch as t
    eye=t.eye(4,device=h.device,dtype=h.dtype)
    a=t.cat([h,eye])
    idx=t.tensor(list(itertools.combinations(range(len(a)),3)),device=a.device)
    planes=a[idx]
    cols=[]
    for i in range(4):
        u,v,w=planes[:,:,[j for j in range(4) if j!=i]].unbind(dim=1)
        cols.append(((-1)**i)*(u*t.linalg.cross(v,w)).sum(1))
    r=t.stack(cols,dim=1)
    n=t.linalg.vector_norm(r,dim=1)
    r=r[n>1e-12]/n[n>1e-12,None]
    return t.cat([r,-r])

def primary(names,rows):
    import torch as t
    h=t.tensor([rows[k] for k in names],device='cuda',dtype=t.float64).reshape(-1,4)
    # Precompute forbidden origin bitsets for each ray. The negative return row is global.
    r=cuda_lines(h);dots=r@h.T
    ban=t.zeros(len(r),dtype=t.int64,device='cuda')
    target=t.zeros((8,4),device='cuda',dtype=h.dtype)
    for j,k in enumerate(names):
        if k=='negative_G':
            bit=255
        else:
            i=int(k[1:3]);bit=1<<i
            if k[4:] in ('front','rear'):target[i]-=h[j]
        ban|=(dots[:,j]>1e-9).long()*bit
    gain=r@target.T
    out={}
    for offset in range(1,255,32):
        p=t.arange(offset,min(offset+32,255),device='cuda',dtype=t.long)
        ok=(p[:,None]&ban[None,:])==0
        merits=gain[None,:,:].masked_fill(~ok[:,:,None],-t.inf)
        best,which=merits.max(dim=1)
        witness=r[which].cpu().numpy()
        for m,n,vals,vec in zip(p.tolist(),ok.sum(1).tolist(),best.tolist(),witness,strict=True):
            included=[i for i in range(8) if m&(1<<i)]
            wins=[i for i in included if vals[i]>1e-8]
            combined=None
            if wins==included:
                d=vec[wins].sum(axis=0)
                combined=(d/np.linalg.norm(d)).tolist()
            out[str(m)]=dict(nonzero=n>0,wins=wins,combined=combined,ray_count=n,
               example=None if not n else vec[0].tolist(),witness={str(i):vec[i].tolist() for i in wins})
    return out

def describe(data,ind):
    nz={int(m) for m,x in data.items() if x['nonzero']}
    good={int(m) for m,x in data.items() if x['combined'] is not None}
    assert good<=nz and len(data)==254
    # 255 is known infeasible from T1316. Never dispatch the full set.
    def minimal(family):
        failed=set(range(1,256))-family
        if ind:return sorted(k for k in failed if not any(l!=k and l&k==l for l in failed))
        return sorted(k for k in failed if all(k^b in family or k==b for b in [1<<i for i in range(8)] if k&b))
    if ind:
        @functools.lru_cache(None)
        def count(mask):
            if mask==0:return [1]+[0]*8
            hist=[0]*9
            for g in good:
                if g&mask==g and g&(mask&-mask):
                    sub=count(mask^g)
                    for j,v in enumerate(sub[:8]):hist[j+1]+=v
            return hist
        hist=count(255)
    else:
        groups=[[1]]
        for i in range(1,8):
            groups=[x[:j]+[x[j]|(1<<i)]+x[j+1:] if j<len(x) else x+[1<<i] for x in groups for j in range(len(x)+1)]
        assert len(groups)==4140
        hist=[0]*9
        for x in groups:
            if all(g in good for g in x):hist[len(x)]+=1
    pairs=[[m,255-m] for m in range(1,128) if m in good and 255-m in good]
    assert hist[2]==len(pairs)
    return dict(by_size=[[i,sum(m.bit_count()==i for m in nz),sum(m.bit_count()==i for m in good)] for i in range(1,9)],
       zero_minimal=minimal(nz),no_common_descent_minimal=minimal(good),partitions=hist,valid_bipartitions=pairs,
       fewest=next((i for i,n in enumerate(hist) if n),None),all_singletons=all(1<<i in good for i in range(8)))
def fixtures(ind):
    test=independent if ind else primary
    # No real rows or labels. Opposite normals force zero along the one cost axis.
    cases={'F00_front':[1.,0.,0.,0.],'F01_rear':[-1.,0.,0.,0.]}
    if ind:
        h=np.array(list(cases.values()))
        assert cpu_query(h,-h,[0,1])['wins']==[]
        assert cpu_query(h[:1],-h[:1],[0])['wins']==[0]
        assert cpu_query(h[:0],np.zeros((1,4)),[0])['wins']==[]
    else:
        z=test(sorted(cases),cases)
        assert z['1']['wins']==[0] and z['3']['nonzero'] and z['3']['wins']==[] and z['4']['wins']==[]
def solve(ind):
    fixtures(ind)
    z=load(B/('INDEPENDENT.json' if ind else 'MAIN.json'))['evidence']
    result={}
    for name,prior in z['levels'].items():
        assert prior['nonzero'] is False and prior['decrease'] is False
        names=prior['keys']
        miss=[i for i in range(8) if not any('F%02d_'%i+t in names for t in ('front','rear'))]
        assert not miss,('UNESTIMABLE',miss)
        rows={k:z['unit'][k] for k in names}
        data=(independent if ind else primary)(names,rows)
        result[name]=dict(rows=rows,groups=data,summary=describe(data,ind))
    return result

def verify_all(out):
    a,b=[load(out/(k+'.json'))['analysis'] for k in ['INDEPENDENT','MAIN']]
    result={};max_err=0.;max_violation=0.;num=0
    for name,x in a.items():
        y=b[name];assert x['summary']==y['summary']
        keys=sorted(x['rows']);assert keys==sorted(y['rows'])
        for k in keys:assert np.max(abs(np.subtract(x['rows'][k],y['rows'][k])))<=1e-9
        for m,aa in x['groups'].items():
            bb=y['groups'][m]
            ii=[i for i in range(8) if int(m)&(1<<i)]
            sub=[k for k in keys if k=='negative_G' or int(k[1:3]) in ii]
            h=np.array([x['rows'][k] for k in sub])
            q=np.array([-np.sum([x['rows'][k] for k in sub if k in ('F%02d_front'%i,'F%02d_rear'%i)],axis=0) for i in ii])
            assert aa['wins']==bb['wins'] and aa['nonzero']==bb['nonzero']
            def check(d,targ):
                d=np.asarray(d)
                assert abs(np.linalg.norm(d)-1)<1e-9
                v=max(0.,float((h@d).max()))
                assert v<=1e-9
                if targ is not None:assert np.min(targ@d)>1e-8
                return v
            for r,cert in zip(np.vstack([np.eye(4),-np.eye(4),q]),aa['certs'],strict=True):
                num+=1
                if cert['positive']:max_violation=max(max_violation,check(cert['vector'],r))
                else:
                    w=np.asarray(cert['dual']);assert w.min()>=0.
                    err=float(np.linalg.norm(h.T@w-r));assert err<=1e-10
                    max_err=max(max_err,err)
            if bb['nonzero']:max_violation=max(max_violation,check(bb['example'],None))
            for i in bb['wins']:max_violation=max(max_violation,check(bb['witness'][str(i)],q[ii.index(i)]))
            for case in (aa,bb):
                if case['combined'] is not None:max_violation=max(max_violation,check(case['combined'],q))
        result[name]=x['summary']
    return dict(summary=result,max_dual_residual=max_err,max_violation=max_violation,checked=num,
                full_set_source='T1316',new_episodes=0,new_updates=0)

if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role is None:
        launch('T1317','t1317_origin_conflict',D/'T1317_ORIGIN_CONFLICT.md',PRE,freeze,
          [[r,Path(__file__).name] for r in ('INDEPENDENT','MAIN','RESULT')],dict(MiB=48,episodes=0,TRAIN_only=True,subsets=254))
    else:
        out=start(role)
        if role=='RESULT':finish(out,role,'TRAIN_CONFLICT_AUDIT',**verify_all(out))
        else:finish(out,role,'SUBSETS_SEALED',analysis=solve(role=='INDEPENDENT'))
