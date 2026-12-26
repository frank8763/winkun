"""Read sealed predictions only. Independently recover the five part envelopes."""
from t1178_control import *
from t1240_response import M,resource
from t1243_geometry import hit,first,yaw,orient
from t1253_shape import mmap,sources,path
from t1246_cross import save
import math,numpy as np
A=R/'t1253_drift_onset'
def five(q,p,model,dev):
    car=np.repeat(q,2,axis=0);centers=p.reshape(-1,2)
    if dev is None:
        from t1179_cold import geometry
        gap=geometry(car,centers,.22,model)
    else:
        from t1179_main import geometry
        gap=geometry(dev,car,centers,np.full(len(car),.22),model)
    return gap.reshape(-1,2,5)*1000
def turn(q,r,cold):
    y=q.copy()
    if cold:
        from t1179_cold import ang
        diff=np.array([ang(b)-ang(a) for a,b in zip(q,r)])
        y[:,3:7]=orient(q,diff,True)
    else:
        a,b=yaw(q),yaw(r)
        # Strip predicted yaw, then apply measured yaw, keeping the prediction's roll/pitch.
        tmp=q.copy();tmp[:,3:7]=orient(q,-a,False)
        y[:,3:7]=orient(tmp,b,False)
    assert np.max(abs(np.exp(1j*yaw(y))-np.exp(1j*yaw(r))))<1.e-10
    return y
def fixture(cold):
    q=np.zeros((3,13));q[:,3]=1.;r=q.copy()
    q[:,3:7]=orient(q,np.array([0.,math.pi-.002,-.3]),cold)
    r[:,3:7]=orient(r,np.array([.34,-math.pi+.001,.6]),cold)
    z=turn(q,r,cold)
    assert np.max(abs(abs(np.sum(z[:,3:7]*r[:,3:7],1))-1.))<1.e-10
    x=np.full((3,2,5),60.);x[0,1,0]=50.;x[1,1,2]=49.;x[2,0,4]=0.;x[2,1,1]=-.1
    m=x.min(2)
    assert hit(m,cold)==['both',3] and first(m<50.,cold)==[3,2]
    return [yaw(z).tolist(),hit(m,cold),first(m<50.,cold),x.argmin(2).tolist()]
def worker(jobs,cold,out):
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=sources(tag);pkt=mmap(A/(tag+'_PACKET.npy'));model=load(M)
    table={}
    for j,(n,i,k,L,start) in enumerate(jobs):
        if j%6==0:resource(out)
        q=path(src,i,k,L,cold)
        table[n]=five(q,pkt[start:start+L,:,:2],model,None) if cold else q
    return table
def forecast(src,out,role,parallel):
    cold=role=='FORECAST'
    m=load(A/(role+'.json'));assert not m['labels_read']
    verify(m['arrays']);index=m['index']
    assert set(index)==set(src['tasks'])
    entries=[(n,v['i'],v['index'],v['T'],v['start']) for n,v in sorted(index.items()) if v['valid']]
    assert len(entries)==610
    pkt=mmap(A/(role+'_PACKET.npy'));bd=sources(role)[2]
    table={n:y for group in parallel(out,role,cold,entries) for n,y in group.items()}
    arr=np.empty((m['steps'],2,5));off=0
    if not cold:
        from t1179_main import Device
        dev=Device();model=load(M)
    for j in range(0,len(entries),18):
        resource(out);batch=entries[j:j+18]
        if not cold:
            q=np.concatenate([table[n] for n,*_ in batch])
            y=five(q,pkt[off:off+len(q),:,:2],model,dev)
            arr[off:off+len(q)]=y
        for n,i,k,L,start in batch:
            assert off==start and index[n]['k']==src['tasks'][n][0]
            g=arr[off:off+L]
            if cold:g[:]=table.pop(n)
            ref=bd[i,:L];d=g.min(2)
            assert abs(g[:,:,0]-pkt[off:off+L,:,2]).max()<=1.e-9
            assert abs(d-ref[:,:,0]).max()<=1.e-9 and np.array_equal(g.argmin(2),ref[:,:,1])
            assert hit(d,cold)==index[n]['event'] and first(d<50.,cold)==index[n]['first50']
            off+=L
    assert off==m['steps']
    return dict(index=index,steps=off,labels_read=False,parts=['body','RL','RR','FL','FR'],
       arrays=save(out,role+'_FIVE',arr))
