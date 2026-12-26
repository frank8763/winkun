"""Read-only provenance of an already failed double-seal. No prediction, label or score."""
from t1178_control import *
import numpy as np
from t1240_response import resource
a=R/'t1301_rear_projection'
v=R/'t1287_drive_attribution'
keys=['FORECAST','MAIN_FORECAST']
def check(cold):
    p=[np.load(a/(k+'_YAW.npy'),mmap_mode='r') for k in keys]
    t=[np.load(a/(k+'_RAYS.npy'),mmap_mode='r') for k in keys]
    if cold:
        d=np.abs(p[0]-p[1]);high=np.amax(d,axis=0);count=np.count_nonzero(d>1.e-9,axis=0)
        rows=np.flatnonzero(np.any(d.reshape(6774,-1)>1e-9,axis=1))
        rm=np.max(abs(t[0]-t[1]));agree=np.array_equal(t[0][:,103:],t[1][:,103:])
    else:
        import torch as th
        def gpu(z):return th.tensor(z,device='cuda',dtype=th.float64)
        z=(gpu(p[1])-gpu(p[0])).abs()
        high=z.amax(0).tolist();count=(z>1e-9).sum(0).tolist()
        rows=th.nonzero(z.reshape(-1,100,8).amax((1,2))>1e-9).ravel().tolist()
        w=(gpu(t[1])-gpu(t[0])).abs();rm=w.max().item();agree=bool(w[:,103:].max().item()==0)
    return dict(max_abs=list(map(float,high)),count=list(map(int,count)),beats=list(map(int,rows)),
                rays_max=float(rm),codes_equal=bool(agree))
def origins(records):
    rows=records['beats'];by=load(a/'FORECAST.json')['data']['arms']
    arr=[np.load(a/(k+'_YAW.npy'),mmap_mode='r') for k in keys]
    idx=[load(v/(k+'.json'))['data']['arms'] for k in keys]
    buf=[np.load(v/(k+'_DRIVE.npy'),mmap_mode='r') for k in keys]
    detail=[]
    for i in rows:
        n,=[n for n,(o,l) in by.items() if o<=i<o+l]
        offset=i-by[n][0];b=slice(i*100,i*100+100)
        rr=[]
        for j in range(2):
            s=idx[j][n]['start']+offset*100
            rr.append(buf[j][s:s+100,22:24])
        detail.append(dict(arm=n,beat=offset+2,index=i,
             g=[float(p[b,6][0]) for p in arr],raw_norm2=[float(r[:,0]@r[:,0]) for r in rr],
             max_input_delta=np.max(abs(rr[0]-rr[1]),axis=0).tolist(),
             max_effect_delta=float(abs(arr[0][b,7]-arr[1][b,7]).max())))
    return detail
def main():
    signal.signal(signal.SIGALRM,timeout);signal.alarm(145)
    with locked():
        h=health()
        reg=load(a/'REGISTRATION.json');assert sha(a/'REGISTRATION.json')=='96376e63a7c2898cf226edb4c0f6ade1f1e7a5f2549697322452cb8144dc7d4b'
        assert sha(S)==reg['prior_status'] and not (a/'SEAL.json').exists()
        assert not list(a.glob('INDEPENDENT*')) and not (a/'MAIN_START.json').exists()
        assert len(list(a.iterdir()))==18
        ids=set(map(tuple,reg['retired']))
        for f in a.glob('*.json'):
            m=load(f)
            if 'pid' in m:ids.add((m['pid'],m['ticks']))
        retire(ids)
        pins={rel(p):sha(p) for p in [*a.iterdir(),Path(__file__).resolve()]}
        for k in keys:
            x=load(a/(k+'.json'));assert not x['labels_read']
            verify(x['arrays']);verify(x['inputs'])
        put(a/'FAULT_CHECK_PLAN.json',dict(**BASE,**h,inputs=pins,retired=sorted(ids),
            question='Is the sole discrepancy >1e-9 in gain, while all step corrections, rays and codes agree at the original tolerance?',
            scope='T1301 SEAL fault only. Archive differences of two existing yaw and ray arrays. Trace offending beats to V87 component magnitudes only. No new forecasts, no labels, no score, no waiver.',
            budget='CPU first, GPU second, each once 677400 x 8 and 6774 x 199. 145 s total, within original 352 MiB.',labels_read=False))
        lhs=check(True);put(a/'FAULT_INDEPENDENT.json',dict(**BASE,**who(),check=lhs,labels_read=False))
        resource(a);rhs=check(False)
        put(a/'FAULT_MAIN.json',dict(**BASE,**who(),check=rhs,labels_read=False))
        assert lhs==rhs and sum(rhs['count'])>0
        verify(pins);detail=origins(lhs)
        put(a/'FAULT_FINDINGS.json',dict(**BASE,**who(),details=detail,labels_read=False,seal_pass=False,scored=False))
        print({k:v for k,v in lhs.items() if k!='beats'},len(detail),len(set(x['arm'] for x in detail)))
        print(sorted(detail,key=lambda t:abs(t['g'][0]-t['g'][1]),reverse=True)[:2])
        print('inputs',len(pins),'retired',len(ids),'size',bytes_used(a))
if __name__=='__main__':main()
