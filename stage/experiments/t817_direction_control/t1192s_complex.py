"""Cold supplemental forecast: differential of sealed offset plus missing axis terms."""
from t1192s_io import *
import math,cmath
def axis(q):
    w,x,y,z=q[:,:][:-1,3:7].T
    return np.exp(1j*np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
def main():
    out=start('COLD5')
    ns,banks,A,data,ref=inputs(out,'COLD5')
    arr=np.empty((572,400,2))
    for i,n in enumerate(ns):
        if i%96==0:health()
        p=data[n];L=p['stop'];g=complex(*p['goal'])
        q=[v[i] for v in banks];ax=[axis(v) for v in q]
        steps=[np.diff(v[:,0]+1j*v[:,1]) for v in q]
        b=ax[-1]
        change=sum((d*(u-b).conjugate()).real for d,u in zip(steps,ax))/3
        estimate=-np.diff(np.r_[0.,A[i]])-change
        vel=np.array([(d/u).real for d,u in zip(steps,ax)])
        assert max(abs(estimate-vel[2]+vel.mean(0)))<1e-12
        arr[i]=np.column_stack([vel[2],estimate])
        pos=(steps[2]/b[0]).cumsum()
        unit=b/b[0]
        moved=pos-(estimate*unit).cumsum()
        assert max(abs(steps[2]))<.02 and max(abs(np.diff(np.r_[0j,moved])))<.02
        def gains(z):
            dist=np.abs(g-np.r_[0j,z])
            h=80*math.fsum(dist[j]-dist[j+1] for j in range(100))
            c=80*math.fsum(dist[j]-dist[j+1] for j in range(100,L))
            return [h,c,h+c]
        old,new=gains(pos),gains(moved)
        assert max(abs(x-y) for x,y in zip(p['ref'],[old[0],old[2]]))<1e-9
        r=g-pos[L-1];D=abs(r)
        vec=[];coef=[];parts=[];bnd=0.
        for a in range(0,400,100):
            cut=max(a,min(a+100,L))
            d=[sum(((v-vel[2])*unit)[a:cut],0j) for v in vel]
            vec.append([[float(t.real),float(t.imag)] for t in d])
            coef.append([float(80*(r.conjugate()*t).real/D) for t in d])
            bnd+=max(map(abs,d))
            parts.append([math.fsum(estimate[a:a+100]),math.fsum(estimate[a:cut]),cut-a])
        assert 0<=bnd<D
        p.update(old=old,new=new,delta=[v-u for u,v in zip(old,new)],r=[float(r.real),float(r.imag)],
            D=float(D),b=float(bnd),penalty=float(40*bnd**2/(D-bnd)),coef=coef,vec=vec,segments=parts)
    record(out,'COLD5',data,arr,ref,'CPU_complex_axis_difference')
if __name__=='__main__':main()
