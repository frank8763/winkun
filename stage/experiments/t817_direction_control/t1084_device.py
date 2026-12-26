"""Optional independent CUDA double precision replay of forecasts and clearance."""
import fcntl
import numpy as np

def verify_gpu(main,records,group,labels,guard,R,IdleGPU):
    with (R.parent/'.stage_gpu.lock').open('rb') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return dict(enabled=False,reason='busy')
        gpu=IdleGPU()
        if not gpu.meta['enabled']:return gpu.meta
        import torch
        def t(a):return torch.as_tensor(np.asarray(a),device='cuda',dtype=torch.float64)
        x=t([r['x'] for r in records]);align,poses,prior=group
        people=t([d['people'] for d in align]);origin=t([d['origin'] for d in align])
        steps=t(np.arange(1,3201));q=(steps-1).long()//100
        lam=(steps-100*q).view(1,-1,1)/100
        err=gaperr=0.;n=nt=0
        for b,f in enumerate(main['folds'][:3]):
            gpu.check();m=f['model'];sl=slice(b*64,b*64+64)
            h=(x[sl]-t(m['mx']))/t(m['sx'])
            for k,par in m['models'].items():
                z=t(par['A']);d=len(z);u=h@t(par['B'])
                a=torch.zeros_like(u[:,0]);seq=[]
                for j in range(12):
                    a=a@z+u[:,j]
                    seq.append(a)
                v=torch.stack(seq,1)*t(m['sy'][:d])+t(m['my'])[:,:d]
                err=max(err,(v-t(main['pred'][k][sl])).abs().max().item());n+=v.numel()
            for start in range(b*64,b*64+64,16):
                guard();gpu.check();ix=slice(start,start+16)
                w=origin[ix];angle=w[:,2:3];c=angle.cos();s=angle.sin();p=people[ix]
                for k in ('Dense','Tilt','Bound','Flat','Body','Step','Roll'):
                    rows=[r[k] for r in main['rows'][ix]]
                    pose=t(poses[ix]).clone();pose[:,:,0]=t([r['lon'] for r in rows])
                    pose=torch.cat((torch.zeros_like(pose[:,:1]),pose),1)
                    a=pose[:,q]*(1-lam)+pose[:,q+1]*lam
                    dx=p[:,None,:,0]-(w[:,:1]+c*a[:,:,0]-s*a[:,:,1])[:,:,None]
                    dy=p[:,None,:,1]+steps[None,:,None]*.002*p[:,None,:,2]-(w[:,1:2]+s*a[:,:,0]+c*a[:,:,1])[:,:,None]
                    yaw=(a[:,:,2]+angle)[:,:,None];co=yaw.cos();si=yaw.sin()
                    ux=((co*dx+si*dy).abs()-.43).clamp(min=0)
                    uy=((co*dy-si*dx).abs()-.27).clamp(min=0)
                    dense=torch.sqrt(ux.square()+uy.square()).amin(1)-p[:,:,3]
                    tilt=t(f['cal']['tilt'])/1000
                    pt=dense if k=='Dense' else dense-tilt
                    lb=pt if k in ('Dense','Tilt') else dense-t(f['cal']['envelope'])/1000
                    past=t([np.subtract(r['components'][:2],r['buffer'][:2]) for r in rows])
                    lower=torch.minimum(lb.amin(1),past.amin(1))
                    e=(pt-t([r['components'][2:4] for r in rows])).abs().max().item()
                    gaperr=max(gaperr,e,(lower-t([r['adjusted'][0] for r in rows])).abs().max().item())
                    nt+=dx.numel()
                    assert (lower>.05+1e-12).tolist()==[r['calibrated'][0] for r in rows]
                gpu.check()
        assert err<1.e-8 and gaperr<1.e-10 and n==192*12*10 and nt==192*7*3200*2
        return dict(**gpu.meta,coordinates=n,max_mm=err,gaps=nt,max_gap_mm=1000*gaperr,
                    peak_bytes=torch.cuda.max_memory_allocated())

