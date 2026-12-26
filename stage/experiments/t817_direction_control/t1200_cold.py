"""CPU counterfactual projections and six-order attribution using complex coordinates."""
from t1200_sources import *
def shapley(values):
    edges=[[] for _ in range(3)]
    for perm in itertools.permutations(range(3)):
        m=0
        for j in perm:
            k=m+(1<<j)
            edges[j].append(values[k]-values[m]);m=k
    mean=[math.fsum(e)/6 for e in edges]
    assert abs(math.fsum(mean)-values[7]+values[0])<=1e-9
    return mean,list(map(min,edges)),list(map(max,edges))
def passage(trace):
    t=[next((i for i,w in enumerate(col,1) if w<=0),401) for col in trace.T]
    j=min(t)
    if j==401:return ['none',0]
    return ['both' if t[0]==t[1] else ['front','rear'][t.index(j)],j]
def run():
    out=start('COLD5')
    ns,f,q,old,z,tracks,model,pins=inputs(out,'COLD5')
    geom,=pure('t1182_cold.py',['geometry'])
    c=max(abs(math.cos(2*math.atan2(model['geom_quat'][j][1],model['geom_quat'][j][0]))) for j in [29,31])
    raw=np.empty((N,200,2,7));rows={}
    raw[:,0,:,:6]=old[:,200,:,None]
    for left in range(0,N,16):
        health()
        sl=slice(left,left+16);nms=ns[sl];size=len(nms)
        base=q[sl,200:]
        pos=base[:,:,0]+1j*base[:,:,1]
        angle=z[sl,200:400,7];spin=z[sl,200:400,6]/.24
        inc=np.diff(pos,axis=1)
        shift=np.zeros_like(pos)
        shift[:,1:]=np.cumsum(inc*np.expm1(1j*angle[:,:-1]),axis=1)
        arc=np.zeros_like(angle)
        arc[:,1:]=np.cumsum(np.abs(inc)*angle[:,:-1]**2/8,axis=1)
        t=tracks[sl]
        people=(t[:,None,:,0]+1j*t[:,None,:,1])+(t[:,None,:,2]+1j*t[:,None,:,3])*np.arange(201,401)[None,:,None]/500
        mixed=[]
        for k in range(1,7):
            a=base[:,1:].copy()
            if k&1:
                a[:,:,0]+=shift[:,1:].real;a[:,:,1]+=shift[:,1:].imag
            if k&2:
                h=np.exp(.5j*angle[:,1:])
                w,x,y,b=base[:,1:,3:7].transpose(2,0,1)
                l=(w+1j*b)*h;r=(x+1j*y)*h
                a[:,:,3:7]=np.stack((l.real,r.real,r.imag,l.imag),2)
            if k&4:
                a[:,:,11]-=spin[:,1:];a[:,:,12]+=spin[:,1:]
            mixed.append(a)
        cars=np.stack(mixed,axis=2).reshape(-1,13)
        for role in (0,1):
            pts=np.repeat(people[:,1:,role].ravel(),6)
            gaps=geom(cars,np.column_stack([pts.real,pts.imag]),.22,model).min(1)
            raw[sl,1:,role,:6]=gaps.reshape(size,199,6)
        u=people-pos[:,:,None]
        M=np.maximum(abs(u),abs(u-shift[:,:,None]))
        V=(abs(shift[:,:,None])**2+(M*angle[:,:,None])**2)/4
        H=math.hypot(.12,.035)*c*abs(spin)
        m=np.maximum(0.,.22+np.minimum(old[sl,200:],raw[sl,:,:,:3].min(3)))
        floor=np.sqrt(np.maximum(0.,m*m-V))-M*(angle[:,:,None]**2)/8-(arc+H)[:,:,None]-.22-1e-9
        raw[sl,:,:,6]=floor
        for i,n in enumerate(nms,left):
            x=f['arms'][n]
            allg=np.broadcast_to(old[i,:,:,None],(400,2,8)).copy()
            allg[200:,:,1:7]=raw[i,:,:,:6];allg[:,:,7]=z[i,1:,8:]
            assert np.all(raw[i,:,:,6]<=allg[200:].min(2))
            L=np.vstack((old[i,:200]-1e-9,raw[i,:,:,6]))
            ev=[passage(allg[:,:,j]) for j in range(8)]
            table=allg[-1].tolist()+allg.min(0).tolist()+[[-12. if v[1] else 0. for v in ev]]
            for j,k,b in [(0,'old','before'),(7,'new','after')]:
                assert ev[j]==x[b][:2] and table[-1][j]==x[k][3]
                assert abs(table[1][j]-x[b][2])<1e-9 and abs(table[3][j]-x[b][3])<1e-9
            phi,lo,hi=zip(*(shapley(v) for v in table))
            rows[n]=dict(values=table,event=ev,phi=list(phi),lo=list(lo),hi=list(hi),lower=L.min(0).tolist(),
                tail=L[-1].tolist(),old=x['old'],new=x['new'],fold=x['fold'],history=x['input'][0])
    save(out,'COLD5',raw,rows,pins,'CPU complex, six permutations')
if __name__=='__main__':run()
