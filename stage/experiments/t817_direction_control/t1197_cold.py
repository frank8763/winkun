"""First source re-expression. Complex-number local coordinates, scalar pair differences."""
from t1197_sources import *
def run():
    out=start('COLD5')
    names,blocks,meta,q,e,prev=source(out,'COLD5')
    for i,n in enumerate(names):
        s=q[i]
        w,x,y,z=s[:,3:7].T.copy()
        a=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        r=cmath.rect(1.,-a[0])
        loc=s[:,0]+1j*s[:,1];loc-=loc[0]
        loc[1:]-=np.cumsum(e[i]*np.exp(1j*a[:-1]))
        loc*=r
        s[:,0]=loc.real;s[:,1]=loc.imag
        phase=cmath.rect(1.,-.5*a[0])
        u=(w+1j*z)*phase;v=(x+1j*y)*phase
        s[:,3:7]=np.column_stack((u.real,v.real,v.imag,u.imag))
    result={}
    for k,ns in blocks.items():
        for i,j in itertools.combinations(range(4),2):
            result[k+':'+str(i)+str(j)]=meta[ns[j]]['Q']-meta[ns[i]]['Q']
    save(out,'COLD5',names,meta,q,result,prev,'CPU complex rotation')
if __name__=='__main__':run()
