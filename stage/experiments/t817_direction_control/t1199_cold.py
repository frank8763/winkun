"""CPU first. Use complex coordinates and step increments, no main route access."""
from t1199_sources import *
def yaw(q):
    w,x,y,z=q[:,3:7].T
    return np.angle(1-2*(y*y+z*z)+2j*(w*z+x*y))
def run():
    out=start('COLD5')
    ns,banks,obs,e,old,base,blocks,model=inputs(out,'COLD5')
    geom,=pure('t1182_cold.py',['geometry'])
    outmat=np.zeros((572,401,10));outmat[:,1:201,8:]=old[:,:200]
    rows={}
    for left in range(0,572,32):
        health()
        names=ns[left:left+32];cars=[];people=[[],[]]
        for i,n in enumerate(names,left):
            d=outmat[i];x=base[n];r=obs[n];L=x['L']
            for j,b in enumerate(banks):
                q=b[i];a=yaw(q);assert max(abs(np.diff(a)))<math.pi
                delta=np.angle(np.exp(1j*np.diff(a[200:])))
                spin=.12*np.diff(q[200:,11:13],axis=0)
                d[201:,2*j]=np.cumsum(spin[:,1]-spin[:,0])
                d[201:,2*j+1]=np.cumsum(delta)
            d[:,6:8]=(d[:,:2]-d[:,4:6]+d[:,2:4]-d[:,4:6])/3.
            D,Y=d[:,6:8].T
            orient=np.exp(1j*a)
            before=np.diff(q[:,0]+1j*q[:,1])-e[i]*orient[:-1]
            shift=before*np.exp(1j*Y[:-1])
            pos=np.r_[0j,np.cumsum(shift)]/orient[0]
            end=complex(*r['goal'])
            assert max(abs(shift))<.02 and min(abs(end-pos[:L+1]))>.35
            assert abs(80*(abs(end)-abs(end-sum(before[:L])/orient[0]))-x['P'])<=1e-9
            Pnew=80*(abs(end)-abs(end-pos[L]))
            unit=orient/ orient[0]*np.exp(1j*Y)
            bearing=(end-pos[1:L+1])/unit[1:L+1]
            Hnew=math.fsum(.03*((1+r['actions'][j//100][0])/2)**2*max(0.,v.real/abs(v)) for j,v in enumerate(bearing))
            u=q.copy();u[:,0]=pos.real;u[:,1]=pos.imag
            w,l,m,z=q[:,3:7].T
            rot=np.exp(.5j*(Y-a[0]))
            f=(w+1j*z)*rot;g=(l+1j*m)*rot
            u[:,3:7]=np.column_stack([f.real,g.real,g.imag,f.imag])
            u[:,11]-=D/.24;u[:,12]+=D/.24
            assert max(abs(np.exp(1j*yaw(u))-unit))<1e-9
            assert max(abs(f.conjugate()*g-(w-1j*z)*(l+1j*m)))<1e-9
            assert max(abs(.12*((u[:,12]-q[:,12])-(u[:,11]-q[:,11]))-D))<1e-9
            cars.append(u[200:400])
            for k,(px,py,vx,vy) in enumerate(r['people']):
                b=complex(px,py)+complex(vx,vy)*np.arange(201,401)/500
                people[k].append(np.column_stack((b.real,b.imag)))
            rows[n]=dict(old=[x['P'],x['terms'][1],x['terms'][3],x['terms'][5],x['scores'][3]],
                new=[float(Pnew),float(Hnew),x['terms'][3]],fold=x['fold'],input=x['input'],L=L,
                before=[x['event'],x['step'],x['last'][1],x['minimum'][1]])
        for k in (0,1):
            g=geom(np.vstack(cars),np.vstack(people[k]),.22,model).min(1)
            outmat[left:left+len(names),201:,8+k]=g.reshape(-1,200)
    for n,d in zip(ns,outmat,strict=True):
        r=rows[n];gap=d[1:,8:]
        hits=[next((j for j,a in enumerate(v,1) if a<=0),401) for v in gap.T]
        first=min(hits)
        ev='none' if first==401 else 'both' if hits[0]==hits[1] else ['front','rear'][hits.index(first)]
        r.update(after=[ev,first if first<401 else 0,float(gap[-1,1]),float(min(gap[:,1]))],
                 first=[v if v<=400 else 0 for v in hits],minimum=gap.min(0).tolist())
        r['new'].append(-12. if first<=400 else 0.)
        r['new'].append(math.fsum(r['new']))
    def sub(a,b):return [float(y-x) for x,y in zip(a,b,strict=True)]
    pairs={};inter={}
    for k,arms in blocks.items():
        for i,j in itertools.combinations(range(4),2):
            a,b=rows[arms[i]],rows[arms[j]]
            pairs[k+':'+str(i)+str(j)]=sub(a['old']+a['new'],b['old']+b['new'])
        inter[k]=sub(pairs[k+':01'],pairs[k+':23'])
    save(out,'COLD5',outmat,rows,pairs,inter,'CPU complex increments')
if __name__=='__main__':run()
