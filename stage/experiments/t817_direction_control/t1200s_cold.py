"""Read the old arrays directly. Scalar first-passage scan, no geometry or forecasts."""
from t1200s_io import *
import numpy as np
def run():
    out=start('COLD5')
    a,b,pins=frozen(out,'COLD5')
    old=np.load(R/'t1195_heading_collision/COLD5.npy',allow_pickle=False)
    new=np.load(Y/'COLD5.npy',allow_pickle=False)[:,1:,8:]
    mix=np.load(F/'COLD5.npy',allow_pickle=False)
    assert np.array_equal(old[:,:200],new[:,:200])
    rows={}
    for j,n in enumerate(sorted(a)):
        if j%160==0:health()
        x=a[n];v=x['values']
        assert len(x['lower'])==len(x['tail'])==2
        for side in range(2):
            assert x['lower'][side]<=x['tail'][side]<=min(v[side])
            assert x['tail'][side]==mix[j,-1,side,6]
            assert x['lower'][side]==min(mix[j,:,side,6].min(),old[j,:200,side].min()-1e-9)
        for m in range(8):
            g=old[j] if m==0 else new[j] if m==7 else np.vstack((old[j,:200],mix[j,:,:,m-1]))
            assert np.all(mix[j,:,:,6]<=g[200:])
            assert [v[k][m] for k in range(4)]==g[-1].tolist()+g.min(0).tolist()
            first=next((k for k,(u,w) in enumerate(g.tolist(),1) if min(u,w)<=0),0)
            role='none' if not first else 'both' if max(g[first-1])<=0 else 'rear' if g[first-1,1]<=0 else 'front'
            assert [role,first]==x['event'][m] and v[4][m]==(-12. if first else 0.)
        for k in range(5):
            assert abs(math.fsum(x['phi'][k])-v[k][7]+v[k][0])<=1e-9
            for c in range(3):
                inc=[v[k][m+(1<<c)]-v[k][m] for m in range(8) if not m&(1<<c)]
                assert abs(min(inc)-x['lo'][k][c])<=1e-9 and abs(max(inc)-x['hi'][k][c])<=1e-9
                assert min(inc)-1e-9<=x['phi'][k][c]<=max(inc)+1e-9
        endpoints=[]
        for m,label in ((0,'old'),(7,'new')):
            q=x[label]
            assert abs(math.fsum(q[:4])-q[4])<=1e-9 and q[3]==v[4][m]
            endpoints.append(x['event'][m]+[v[1][m],v[3][m]])
        rows[n]=dict(edge=endpoints,history=x['history'],fold=x['fold'],lower=x['lower'])
    emit(out,'COLD5',rows,pins,'CPU scalar')
if __name__=='__main__':run()
