"""CPU reference: rotate each original step in the complex plane."""
from t1194_sources import *
import cmath,math
def run():
    out=start('COLD5')
    ns,meta,bank,e=inputs(out,'COLD5')
    z=np.empty((572,400,2))
    for i,n in enumerate(ns):
        if i%64==0:health()
        q=bank[i];p=meta[n];L=p['stop']
        g=complex(*p['goal'])
        w,x,y,r=q[:-1,3:7].T
        a=np.exp(1j*np.arctan2(2*(w*r+x*y),1-2*(y*y+r*r)))
        d=np.diff(q[:,0]+1j*q[:,1])
        for j,s in enumerate((d,d-e[i]*a)):
            assert max(abs(s))<.02
            dist=abs(g-np.r_[0j,np.cumsum(s/a[0])])
            z[i,:,j]=-80*np.diff(dist)
            v=z[i,:,j];ref=p[('old','new')[j]]
            assert max(abs(u-b) for u,b in zip([math.fsum(v[:100]),math.fsum(v[100:L]),math.fsum(v[:L])],ref,strict=True))<=1e-9
    snapshot(out,'COLD5',meta,z,'CPU complex steps')
if __name__=='__main__':run()
