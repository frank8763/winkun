"""Verify the four-condition study with Python and NumPy, without simulation or fitting."""
import hashlib,json,math
from pathlib import Path
import numpy as np
from scan_features import features
folder=Path(__file__).resolve().parent
def read(name):return json.loads((folder/name).read_bytes())
def close(a,b):np.testing.assert_allclose(a,b,rtol=1.e-7,atol=1.e-7)
def sign(x):return np.sign(np.where(abs(x)>1.e-12,x,0.))
def check():
    if (folder/'SHA256SUMS').exists():
        for ln in (folder/'SHA256SUMS').read_text().splitlines():
            h,k=ln.split()
            assert hashlib.sha256((folder/k).read_bytes()).hexdigest()==h
    a=read('study_D.json');rows=a['starts'];summary=a['summary'];dev=read('development_checks.json')
    assert [r['index'] for r in rows]==list(range(192))
    get=lambda k:np.asarray([r[k] for r in rows])
    y=1.-np.clip(get('gaps').min(2)*10.,0.,1.)
    delta=y[:,0]-y[:,1]
    close(delta,get('delta'))
    print('Development   144 layouts, 6 grouped folds')
    from objective import inspect
    original=read('ridge.json')
    candidate=read('joint.json')
    diag=inspect(read('development.json'),dev,original['split'],candidate)
    for k in ('split','joint'):
        z=diag[k]
        print(k,'training contrast RMSE in mm %.6f   objective %.9f   active hinge %d'%(z['gap_rmse_mm'],z['total'],z['positive_slack']))
        print('    recorded out-of-fold scores',z['oof']['all'])
    print('Development gained, lost',len(diag['gained']),len(diag['lost']))
    print('Study D   48 layouts, 192 starts, 576 physical trajectories')
    for j,k in enumerate(('nominal','smaller','larger')):
        outcomes=[r['arms'][j] for r in rows]
        assert all(v['clear']==(v['outcome']=='arrival' and min(v['gap'])>=.05) for v in outcomes)
        s=np.array([v['clear'] for v in outcomes]);assert np.array_equal(s,get('center') if j==0 else get('safe')[:,j-1])
        print(k,'arrival, safe, contact, timeout, boundary, steps',
              *[sum(v['outcome']==t for v in outcomes) for t in ['arrival']],int(s.sum()),
              *[sum(v['outcome']==t for v in outcomes) for t in ['collision','timeout','boundary']],sum(v['steps'] for v in outcomes))
    eligible=(get('prefix')>=.05)&(abs(delta)>=.01)
    lo,hi=get('safe').T
    small=lo&~hi
    print('Eligible, only smaller of interventions safe, only smaller of all three safe',int(eligible.sum()),int(small.sum()),int((small&~get('center')).sum()))
    estimates=[];missing=[]
    for r in rows:
        try:v=features(r['scan'],r['actions'])
        except (AssertionError,ValueError,ZeroDivisionError,np.linalg.LinAlgError):
            assert r['x'] is None
            missing.append(r['index']);v=[0.]*21
        else:close(v,r['x'])
        estimates.append(v)
    print('Unresolved geometry',missing)
    x=np.array(estimates)
    preds={};gaps_by_model={}
    def standard(w):return ((x-np.array(w['mean']))/np.array(w['scale'])).clip(-4.,4.)
    for k,w in dict(original,joint=candidate).items():
        z=standard(w)
        if k=='speed_only':z[:,[j for j in range(21) if j not in [3,8]]]=0.
        if k=='no_motion':z[:,[3,4,8,9]]=0.
        h=np.stack([np.ones(192),*z.T,*[z[:,i]*z[:,j] for i in range(21) for j in range(i,21)]],1)
        raw=h@w['coef']
        if missing:raw[missing]=a['fallback'][k]
        if k=='direct':p=raw[:,1].clip(-1.,1.)
        else:
            gaps=raw.reshape(-1,2,2)
            if k in ('joint','split'):gaps_by_model[k]=gaps
            nearest=gaps[:,:,0] if k=='sorted' else np.min(gaps,2)
            risk=(1.-10*nearest).clip(0.,1.);p=risk[:,0]-risk[:,1]
        preds[k]=p
    mlp=read('direct.json')
    z=standard(mlp);members=[]
    for aa,b,c,d,e,f in zip(*mlp['params']):
        u=(z@aa+b).clip(min=0)
        u=(u@c+d).clip(min=0)
        members.append((u@e+f).ravel())
    p=(np.mean(members,0)*mlp['ys']+mlp['ym']).clip(-1.,1.)
    if missing:p[missing]=mlp['ym']
    preds['mlp']=p
    ok={};orig=get('center')
    boot=np.random.default_rng(2026121615).integers(0,48,(2000,48))
    for name,p in preds.items():
        ref=np.array([r['pred'][name] for r in rows])
        close(ref,p);assert np.array_equal(sign(p),sign(ref)),name
        valid=sign(p)==sign(delta);ok[name]=valid&eligible
        rmse=np.mean((p-delta)**2)**.5;mae=np.mean(abs(p-delta))
        z=summary['arms'][name]
        close([rmse,mae],[z['rmse'],z['mae']]);assert z['active']['correct']==int(ok[name].sum())
        for mask,tag in [(small,'low_only'),(small&orig,'low_center_safe'),(small&~orig,'low_alone')]:
            assert z[tag]['n']==int(mask.sum()) and z[tag]['correct']==int(((sign(p)<0)&mask).sum())
        print(name,'RMSE %.7f   MAE %.7f   direction %d   smaller-only %d'%(rmse,mae,ok[name].sum(),z['low_only']['correct']))
        if name!='joint':
            d=(abs(preds['joint']-delta)-abs(p-delta)).reshape(48,4).mean(1)
            draws=d[boot].mean(1);bounds=np.percentile(draws,[2.5,97.5])
            close(summary['vs'][name]['ci'],bounds)
            print('  joint minus comparator MAE %+.7f [%+.7f, %+.7f]'%(d.mean(),*bounds))
    measured_roles=get('gaps').argmin(2)
    for name,gaps in gaps_by_model.items():
        roles=gaps.argmin(2);stat=a['role_check'][name]
        same=(roles==measured_roles).all(1)
        assert same.sum()==stat['exact']
        assert np.flatnonzero(same&eligible&~ok[name]).tolist()==stat['miss_despite_exact']
        picked=np.take_along_axis(gaps,measured_roles[:,:,None],axis=2)[:,:,0]
        risk=np.clip(1.-picked*10.,0,1)
        truth_role=eligible&(sign(risk[:,0]-risk[:,1])==sign(delta))
        assert truth_role.sum()==stat['oracle_correct']
        assert np.flatnonzero(truth_role&~ok[name]).tolist()==stat['oracle_gained']
        assert np.flatnonzero(ok[name]&~truth_role).tolist()==stat['oracle_lost']
        print(name,'both roles right, errors despite this, correct with measured roles',same.sum(),len(stat['miss_despite_exact']),truth_role.sum())
    for ref in ('direct','mlp','sorted','speed_only'):
        z=(abs(preds['split']-delta)-abs(preds[ref]-delta)).reshape(48,4).mean(1)
        ci=np.percentile(z[boot].mean(1),[2.5,97.5])
        close(a['original_contrasts'][ref]['ci'],ci)
        print('Original minus',ref,'MAE %+.7f [%+.7f, %+.7f]'%(z.mean(),*ci))
    print('Both endpoints correct on eligible pairs. Order is ridge, MLP, sorted, speed-only, original and joint.')
    for side in ['front','rear']:
        who=int(side=='rear')
        for tag,idx in [('speed',[(0,1),(2,3)]),('distance',[(0,2),(1,3)]),('conflict',[(1,2)])]:
            edges=[(4*f+j,4*f+k) for f in range(who,48,2) for j,k in idx]
            left,right=np.array(edges).T
            q=get('conditions')[:,who,:]
            d,v=q[left,0]-q[right,0],q[left,1]-q[right,1]
            close(d,0. if tag=='speed' else [.05,.07][who])
            close(v,0. if tag=='distance' else (1 if tag=='conflict' else -1)*[.04,.046][who])
            close(get('conditions')[left,1-who],get('conditions')[right,1-who])
            if tag=='conflict':assert (q[left,0]/q[left,1]<q[right,0]/q[right,1]).all()
            for group in ['reverse','same']:
                keep=(eligible[left]&eligible[right])&((delta[left]*delta[right]<0)==(group=='reverse'))
                u,w=left[keep],right[keep]
                z=a['sides'][side][tag+'_'+group]
                assert z['n']==len(u) and z['layouts']==len(set(u//4))
                ans=[]
                for k in ('direct','mlp','sorted','speed_only','split','joint'):
                    ans.append(int((ok[k][u]&ok[k][w]).sum()))
                    if len(u):assert ans[-1]==z[k]['both']
                print(side,tag,group,'n',len(u),'layouts',z['layouts'],*ans)
        for tag in ['reverse','same']:
            f=np.arange(who,48,2)*4
            u=np.stack([f,f+1,f,f+2],1).ravel()
            w=np.stack([f+2,f+3,f+1,f+3],1).ravel()
            keep=(eligible[u]&eligible[w])&((delta[u]*delta[w]<0)==(tag=='reverse'))
            t=a['sides'][side][tag+'_all']
            assert sum(keep)==t['n'] and len(set(u[keep]//4))==t['layouts']
            right={k:keep&ok[k][u]&ok[k][w] for k in ok}
            assert all(int(v.sum())==t[k]['both'] for k,v in right.items())
            prior=right['split'];current=right['joint']
            diff=[int(mask.sum()) for mask in (prior&current,prior&~current,current&~prior)]
            assert diff==[len(t['vs_split'][k]) for k in ['kept','lost','gained']]
            print(side,tag,'original/joint kept, lost, gained',*diff)
    for held,changes in [('distance',[(0,1),(2,3)]),('speed',[(0,2),(1,3)])]:
        ceiling=0
        for f in range(48):
            for i,j in changes:
                idx=np.array([4*f+i,4*f+j])
                signs=sign(delta[idx][eligible[idx]])
                ceiling+=max(int((signs<0).sum()),int((signs>0).sum()))
        assert ceiling==a['bounds']['all'][held]['ceiling']
        print('Upper bound from true',held,'alone',ceiling,'of',int(eligible.sum()))
    print('Joint relative to original. Corrected, newly missed or tied',
          np.where(ok['joint']&~ok['split'])[0].tolist(),np.where(ok['split']&~ok['joint'])[0].tolist())
    for k in ('split','joint','mlp'):
        print('Smaller-only misses or ties',k,np.where(small&(sign(preds[k])>=0))[0].tolist())
    full=eligible.reshape(48,4).all(1)
    assert np.flatnonzero(full).tolist()==[entry['family'] for entry in a['patterns']]
    print('Four eligible starts per layout',int(full.sum()))
    for k in ('split','joint','mlp'):
        correct=ok[k].reshape(48,4).all(1)
        print('All four correct',k,int(correct.sum()))
        for row in a['patterns']:
            sl=slice(4*row['family'],4*row['family']+4)
            assert row['signs']['truth']==sign(delta[sl]).tolist() and row['signs'][k]==sign(preds[k][sl]).tolist()
    print('Verified from recorded scans, frozen parameters and derived labels.')
if __name__=='__main__':check()


