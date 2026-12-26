"""Locate discrepancies solely from the signed command tapes."""
import t915_pair as p
from t915_pair import sys,os,np,Path,fcntl,ExitStack,read,write,base,core,fixed,leases,guard,ds
import time,traceback
HERE=Path(__file__).resolve()
DOC=base.DOC/'T915_COMMAND_CHECK.md'
A=base.DOC/'T915_COMMAND_CHECK_AUTHORIZATION.json'
D=p.OUT/'diagnosis'
def main():
    guard()
    a=read(p.AUTH);leases.verify_inputs(a)
    rec=p.end('measure')
    old=p.OUT/'audit/FAILED.json'
    assert 'q.command' in read(old)['error']
    files=[HERE,DOC,p.AUTH,old,*sorted(f for g in ('measure','motion','verify','zero') for f in (p.OUT/g).rglob('*') if f.is_file())]
    write(A,dict(inputs={base.pin(f):fixed.sha(f) for f in files},steps=0,cap_per_mode=16336))
    D.mkdir()
    write(D/'START.json',dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),auth=fixed.sha(p.AUTH),extra=fixed.sha(A)))
    ds.guard=guard
    try:
        rows={}
        with ExitStack() as stack:
            sys.path.insert(0,str(base.ref.GEOMETRY.parent))
            (D/'LEASE_14.u8').write_bytes(bytes([14]))
            core.rr.folder=lambda n:D
            sys.argv[:]=[str(p.HERE),'worker',D.name,'14']
            C,L,N,_=core.rr.live_bind(stack,14)
            _,model,_=ds.setup()
            for j in range(8):
                guard()
                c=p.end('motion')['cards'][str(j//2)]
                ep=p.OUT/'measure'/f'slot{j}'/str(j)
                for f,h in rec[str(j)]['hashes'].items():assert fixed.sha(ep/f)==h
                with np.load(ep/'trace.npz') as z:x,u,pos=z['states'],z['actions'],z['poses']
                phys=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
                h=np.load(p.OUT/'motion'/f'{j//2}.npy')
                assert len(x)==len(u)==len(pos)<=2042
                for mode in ['audit','worker']:
                    sys.argv[1]=mode
                    q=p.Actor(L,a['methods'][j%2],model,c,a['cal'])
                    pred=[]
                    for k,item in enumerate(x):
                        guard()
                        centers=phys[k*100-1,7:].reshape(5,2) if k else h[0,:,:2]
                        pred.append(q.command(k,item,pos[k],centers))
                    v=np.stack(pred)
                    bad=np.flatnonzero(np.any(v!=u,axis=1))
                    first=int(bad[0]) if len(bad) else None
                    item=dict(count=len(x),bad=len(bad),first=first,max_error=float(abs(v-u).max()),sat=q.sat,spin=q.spin)
                    if len(bad):item.update(observed=u[first].tolist(),predicted=v[first].tolist())
                    rows[f'{j}_{mode}']=item
                    print(j,mode,item,flush=True)
        write(D/'RESULT.json',dict(rows=rows,new_steps=0))
        write(D/'END.json',dict(state='PASS',wait=p.wait))
    except BaseException:
        write(D/'FAILED.json',dict(error=traceback.format_exc(),steps=0))
        raise
if __name__=='__main__':
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
