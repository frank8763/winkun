from t1204_register import *
import math
if __name__=='__main__':
    role=os.environ['STAGE_ROLE'];out=start(role)
    view=role=='CHECK'
    names=('COLD_VIEW','MAIN_VIEW') if view else ('INDEPENDENT','MAIN')
    a,b=[load(out/(n+'.json'))['findings'] for n in names]
    assert a.keys()==b.keys();errs=[];results={}
    def close(x,y):
        assert math.isfinite(x-y) and abs(x-y)<=1e-9,(x,y)
        errs.append(abs(x-y))
    if view:
        assert len(a)==2052
        for k in a:
            for v,w in zip(a[k],b[k],strict=True):close(v,w)
    else:
        for key,n in [('origin',780),('ordered',3875)]:
            x,y=a[key],b[key]
            assert len(x['signs'])==n and x['signs']==y['signs']
            for field in ('real','box','constant_fail'):assert x[field]==y[field]
            assert x['limits'].keys()==y['limits'].keys()
            for side,u in x['limits'].items():
                v=y['limits'][side]
                assert u[:2]==v[:2]
                close(u[2],v[2])
                for i,j in zip(u[4],v[4],strict=True):close(i,j)
            results[key]={k:v for k,v in x.items() if k!='signs'}
    finish(out,role,'SEALED' if view else 'BOUNDS_ONLY',findings=results,maximum_difference=max(errs),numbers=len(errs))
