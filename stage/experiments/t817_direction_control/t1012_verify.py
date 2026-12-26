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
    a=read('study_C.json');rows=a['starts'];summary=a['summary'];dev=read('development_checks.json')
    assert [r['index'] for r in rows]==list(range(192))
    get=lambda k:np.asarray([r[k] for r in rows])
    y=1.-np.clip(get('gaps').min(2)*10.,0.,1.)
    delta=y[:,0]-y[:,1]
    close(delta,get('delta'))
    print('Development   144 layouts, 6 grouped folds')
    for model in ('ridge','mlp'):
        residual=np.array(dev[model])-dev['target']
        print(model,'RMSE %.7f   MAE %.7f'%(np.sqrt(np.mean(residual**2)),np.mean(abs(residual))))
    for lab,data in read('prior_AB.json').items():
        t=np.asarray(data['delta']);p=np.asarray(data['mlp']);q=np.asarray(data['split'])
        x=(abs(q-t)-abs(p-t)).reshape(48,4).mean(1)
        ix=np.random.default_rng(data['seed']).integers(0,48,(2000,48))
        close(x.mean(),data['paired']);close(np.quantile(x[ix].mean(1),[.025,.975]),data['ci'])
        close(np.sqrt(np.mean((p-t)**2)),data['metrics']['mlp']['rmse'])
        print('Descriptive study',lab,'paired MAE difference %+.7f'%x.mean())
    print('Study C   48 layouts, 192 starts, 576 physical trajectories')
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
    preds={}
    def standard(w):return ((x-np.array(w['mean']))/np.array(w['scale'])).clip(-4.,4.)
    for k,w in read('ridge.json').items():
        z=standard(w)
        if k=='speed_only':z[:,[j for j in range(21) if j not in [3,8]]]=0.
        if k=='no_motion':z[:,[3,4,8,9]]=0.
        h=np.stack([np.ones(192),*z.T,*[z[:,i]*z[:,j] for i in range(21) for j in range(i,21)]],1)
        raw=h@w['coef']
        if missing:raw[missing]=a['fallback'][k]
        if k=='direct':p=raw[:,1].clip(-1.,1.)
        else:
            gaps=raw.reshape(-1,2,2)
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
    boot=np.random.default_rng(2026121612).integers(0,48,(2000,48))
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
        if name!='split':
            d=(abs(preds['split']-delta)-abs(p-delta)).reshape(48,4).mean(1)
            draws=d[boot].mean(1);bounds=np.percentile(draws,[2.5,97.5])
            close(summary['vs'][name]['ci'],bounds)
            print('  person-specific minus comparator MAE %+.7f [%+.7f, %+.7f]'%(d.mean(),*bounds))
    print('Both endpoints correct on eligible pairs. Order: ridge, MLP, sorted, speed-only, person-specific.')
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
                for k in ('direct','mlp','sorted','speed_only','split'):
                    ans.append(int((ok[k][u]&ok[k][w]).sum()))
                    if len(u):assert ans[-1]==z[k]['both']
                print(side,tag,group,'n',len(u),'layouts',z['layouts'],*ans)
    for held,changes in [('distance',[(0,1),(2,3)]),('speed',[(0,2),(1,3)])]:
        ceiling=0
        for f in range(48):
            for i,j in changes:
                idx=np.array([4*f+i,4*f+j])
                signs=sign(delta[idx][eligible[idx]])
                ceiling+=max(int((signs<0).sum()),int((signs>0).sum()))
        assert ceiling==a['bounds']['all'][held]['ceiling']
        print('Upper bound from true',held,'alone',ceiling,'of',int(eligible.sum()))
    print('Verified from recorded scans, frozen parameters and derived labels.')
if __name__=='__main__':check()

