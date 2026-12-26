"""Diagnose the signed drive residual on held-out case 2 without changing any action."""
from t933_crowd import *
root=fixed.RUNS/'t933_readout'
def inspect():
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    ep=OUT/'measure/slot2/2'
    with np.load(ep/'trace.npz') as v:z=dict(v)
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
    gain=read(frozen.train/'round2/RESULT.json')['update']['safeNN']['gain']
    rows=[]
    with ExitStack() as stack:
        L,_=l.bind(stack,root,14);sys.argv[1]='audit'
        actor=Actor(L,'T931safeNN',None,None,read(AUTH))
        for k,x in enumerate(z['states']):
            guard();u=actor.command(k,x,None,None)
            assert np.array_equal(u,z['actions'][k])
            if k<265:continue
            q=actor.q;px,py,yaw=z['poses'][k];c,s=math.cos(yaw),math.sin(yaw)
            matched=[]
            for _,(dx,dy),_,_ in q.events[-1]:
                pos=(px+c*dx-s*dy,py+s*dx+c*dy)
                err,j=min((math.dist(pos,a[k*100-1,7+2*j:9+2*j]),j) for j in range(5))
                if err<.015:matched.append(j)
            first=back=front=0.
            if q.pool[-1] is not None:
                first,_,b,v,_=q.pool[-1];back=b*gain[0];front=v*gain[1]
            delta=3.2*math.tanh(first+back+front)*q.risk[-1]
            assert abs(delta-q.deltas[-1][0])<1e-10
            rows.append(dict(t=k*.2,observed=matched,head=first,back=back,front=front,delta=delta,drive=float(u[0])))
    summary=dict(n=len(rows),matched4=sum(4 in v['observed'] for v in rows),positive=sum(v['delta']>0 for v in rows),
        front_positive=sum(v['front']>0 for v in rows),drive_positive=sum(v['drive']>0 for v in rows),gain=gain)
    write(root/'DETAIL.json',dict(summary=summary,rows=rows));print(summary)
    t.receipt([HERE,OUT/'LOCAL_READBACK.json',root/'DETAIL.json',Path(__file__)],root/'LOCAL_READBACK.json')
if __name__=='__main__':
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);root.mkdir();inspect()
