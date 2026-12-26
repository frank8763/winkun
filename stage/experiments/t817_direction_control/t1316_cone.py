"""T1316: certificates for the already sealed four-dimensional secants. No policy imports."""
from t1178_control import *
import numpy as np
import math,itertools
B=R/'t1315a_remaining'
DOC=D/'T1316_CONE.md'
PRE='8d1ea1a0d89f6e82ae1cbfcff1d6c45869891498208b39db811584951f64d291'
ANCHOR='e43a317fe4bff080d41fa5ef7c94abc33cc45afac565b7c331f62f41996cbae7'

def freeze():
    receipt=B/'RECEIPT.sha256'
    assert sha(receipt)==ANCHOR
    pins={rel(receipt):ANCHOR}
    def ledger(p):return {s[66:]:s[:64] for s in p.read_text().splitlines()}
    pins.update(ledger(receipt));verify(pins)
    items=ledger(B/'SHA256.txt')
    names=['REGISTRATION.json','CLOSEOUT.json','TRAIN_AUDIT/SEAL.json','TRAIN_PRIMARY.json','TRAIN/SEAL.json','ADMISSION.json']
    files=[B/n for n in names]+list(B.rglob('*_PIDS.json'))
    for f in files:pins[rel(f)]=items[rel(f)]
    verify(pins)
    r=load(B/'REGISTRATION.json');ids=r['retired']+[[r['pid'],r['ticks']]]
    for f in B.rglob('*_PIDS.json'):ids.extend(load(f)['ids'])
    assert r['probe_eps']==.12 and r['budget']['science']==112
    assert [k for k,c in sorted(r['cards'].items()) if c['split']=='TRAIN']==['F%02d'%i for i in range(8)]
    assert all(r['cards']['F%02d'%i]['stress']==(i>=4) for i in range(8))
    return pins,ids,dict(parent=ANCHOR,split='sealed TRAIN only',episodes=64,eps=.12,axes=4)

def cpu_rows():
    r=load(B/'TRAIN_AUDIT/SEAL.json')['episodes'];assert len(r)==64
    raw={};ret=[]
    for i in range(8):
        tag='F%02d'%i
        def at(j,s):
            x=r[tag+'_D'+str(j)+s]
            return [max(0.,1.-x['gap'][k]/.05)**2 for k in range(2)]+[int(x['outcome']=='collision'),int(x['outcome']!='arrival'),int(not x['safe']),-x['G']]
        tab=[[(a-b)/.24 for a,b in zip(at(j,'p'),at(j,'m'))] for j in range(4)]
        for n,name in enumerate(['front','rear','collision','nonarrival','ordinary']):
            if n!=4 or i<4:raw[tag+'_'+name]=[row[n] for row in tab]
        ret.append([row[-1] for row in tab])
    raw['negative_G']=[math.fsum(x)/8 for x in zip(*ret)]
    return raw

def gpu_rows(t):
    x=load(B/'TRAIN_PRIMARY.json')['rows']
    assert sorted(x)==['F%02d_D%d%s'%(i,j,s) for i in range(8) for j in range(4) for s in 'mp']
    v=t.tensor([[*z['gap'][:2],z['outcome']=='collision',z['outcome']!='arrival',
            z['outcome']!='arrival' or min(z['gap'])<.05,-z['G']] for _,z in sorted(x.items())],
            dtype=t.float64,device='cuda').reshape(8,4,2,6)
    v[:,:,:,:2]=((.05-v[:,:,:,:2]).clamp(min=0)*20).square()
    a=((v[:,:,1]-v[:,:,0])/(2*.12)).transpose(1,2)
    out={'negative_G':a[:,5].mean(0).tolist()}
    for j,n in enumerate(('front','rear','collision','nonarrival','ordinary')):
        for i in range(4 if j==4 else 8):out['F%02d_'%i+n]=a[i,j].tolist()
    return out

def cold(H,Q):
    # Lawson-Hanson projection with active-column least squares.
    A=H.T
    result=[]
    for q in Q:
        coef=np.zeros(len(H));use=np.zeros(len(H),bool)
        for _ in range(200):
            w=A.T@(q-A@coef)
            if not ((~use)&(w>1e-12)).any():break
            use[int(np.argmax(np.where(use,-np.inf,w)))]=True
            for _ in range(200):
                z=np.zeros_like(coef)
                z[use]=np.linalg.lstsq(A[:,use],q,rcond=None)[0]
                bad=use&(z<=0)
                if not bad.any():coef=z;break
                div=coef[bad]-z[bad]
                step=np.min(np.divide(coef[bad],div,out=np.zeros_like(div),where=div>0))
                coef+=step*(z-coef);use[coef<=1e-13]=False;coef[~use]=0
            else:raise ArithmeticError('inner')
        else:raise ArithmeticError('outer')
        residual=q-A@coef
        err=float(np.linalg.norm(residual))
        assert np.all(coef>=0.) and np.isfinite(err)
        d=residual/err if err>1e-10 else np.zeros(4)
        if err>1e-10:assert (H@d).max(initial=-1.)<=1e-9 and q@d>1e-8
        result.append(dict(positive=err>1e-10,dual=coef.tolist(),distance=err,vector=d.tolist()))
    return result

def rays(H,Q):
    import torch as t
    mat=lambda x:t.as_tensor(x,device='cuda',dtype=t.float64)
    h=mat(H)
    planes=t.cat([h,mat(np.eye(4))])
    ids=t.tensor(list(itertools.combinations(range(len(planes)),3)),device='cuda')
    v=planes[ids]
    def det(a,b,c):
        return (v[:,0,a]*(v[:,1,b]*v[:,2,c]-v[:,1,c]*v[:,2,b])
               +v[:,0,b]*(v[:,1,c]*v[:,2,a]-v[:,1,a]*v[:,2,c])
               +v[:,0,c]*(v[:,1,a]*v[:,2,b]-v[:,1,b]*v[:,2,a]))
    z=t.stack([det(1,2,3),-det(0,2,3),det(0,1,3),-det(0,1,2)],dim=1)
    norm=t.linalg.vector_norm(z,dim=1);ok=norm>1e-12
    z=z[ok]/norm[ok,None]
    u=t.cat([z,-z])
    u=u[((u@h.T)<=1e-9).all(dim=1)]
    cand=t.cat([u,t.zeros((1,4),device='cuda',dtype=t.float64)])
    val,ix=(mat(Q)@cand.T).max(dim=1)
    return [dict(positive=bool(y>1e-8),maximum=y,vector=d,triple_count=len(ids),valid_rays_with_repeats=len(u))
         for y,d in zip(val.tolist(),cand[ix].tolist())]

def run(ind):
    solve=cold if ind else rays
    I=np.eye(4)
    for h,expected in [(I[:0],(True,False)),(I[:1],(True,True)),(np.r_[I,-I],(False,False)),(np.r_[I[:1],-I[:1]],(True,False))]:
        p=solve(h,np.vstack([I,-I,-h.sum(axis=0)]))
        assert (any(x['positive'] for x in p[:8]),p[8]['positive'])==expected
    if ind:raw=cpu_rows()
    else:
        import torch as t
        raw=gpu_rows(t)
    assert len(raw)==37
    h={}
    for k,row in raw.items():
        n=math.sqrt(math.fsum(x*x for x in row)) if ind else np.linalg.norm(row)
        assert math.isfinite(n)
        if n>1e-12:h[k]=(np.array(row)/n).tolist()
    people=sorted(k for k in h if k.endswith(('_front','_rear')))
    q=np.vstack([I,-I,-np.asarray([h[k] for k in people]).reshape(-1,4).sum(axis=0)])
    levels={}
    for name,keys in [('people',people),('joint',sorted(h))]:
        a=np.array([h[k] for k in keys]).reshape(-1,4)
        ans=solve(a,q)
        levels[name]=dict(keys=keys,certificates=ans,nonzero=any(x['positive'] for x in ans[:8]),
                       decrease=ans[8]['positive'] if people else None)
    return dict(raw=raw,unit=h,zero=sorted(set(raw)-set(h)),queries=q.tolist(),levels=levels)

def validate(out):
    u,v=[load(out/(r+'.json'))['evidence'] for r in ('INDEPENDENT','MAIN')]
    assert u['zero']==v['zero']
    error=0.
    for k in ['raw','unit']:
        assert set(u[k])==set(v[k])
        for n in u[k]:error=max(error,float(np.abs(np.subtract(u[k][n],v[k][n])).max()))
    assert error<=1e-9
    res={}
    for name,level in u['levels'].items():
        other=v['levels'][name]
        keys=level['keys']
        assert keys==other['keys'] and level['nonzero']==other['nonzero'] and level['decrease']==other['decrease']
        H=np.array([u['unit'][k] for k in keys]).reshape(-1,4)
        bound=[];violation=[]
        for q,x,y in zip(np.array(u['queries']),level['certificates'],other['certificates'],strict=True):
            assert x['positive']==y['positive']
            lam=np.array(x['dual'])
            assert (lam>=0).all()
            if not x['positive']:
                e=float(np.linalg.norm(q-H.T@lam));bound.append(e);assert e<=1e-10 and y['maximum']<=1e-8
            else:
                for item in (x,y):
                    d=np.array(item['vector'])
                    assert abs(np.linalg.norm(d)-1)<1e-9 and q@d>1e-8
                    violation.append(float((H@d).max(initial=0.)));assert violation[-1]<=1e-9
        res[name]=dict(nonzero=level['nonzero'],strict_person_descent=level['decrease'],rows=len(keys),
             dual_bound_max=max(bound,default=0.),dual_proofs=len(bound),violation=max(violation,default=0.),
             triples=other['certificates'][0]['triple_count'])
    return dict(levels=res,zero=u['zero'],max_error=error,old_gate='NO-GO',consumed_episodes=0,new_updates=0)

if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role is None:
        launch('T1316','t1316_cone',DOC,PRE,freeze,[[k,Path(__file__).name] for k in ('INDEPENDENT','MAIN','RESULT')],
           dict(MiB=32,episodes=0,updates=0,TRAIN_only=True,allow_expansion=False))
    else:
        out=start(role)
        if role=='RESULT':finish(out,role,'OFFLINE_ONLY',**validate(out))
        else:
            assert role in ('INDEPENDENT','MAIN')
            finish(out,role,'CERTIFICATES',evidence=run(role=='INDEPENDENT'))
