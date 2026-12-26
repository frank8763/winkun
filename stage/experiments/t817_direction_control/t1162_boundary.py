"""Primary: extrapolation and last-observation lower bounds with legal upper witnesses."""
from fractions import Fraction as Q
from t1162_control import start,finish,health,isolation

def run():
    out=start('MAIN')
    import torch
    assert torch.cuda.is_available()
    windows=[[0,100],[100,200],[0,100,200,300,400,500],[100,200,300,400,500,600]]
    specs={'A_main':('.946','1.014','.525','1.33','1.53'),
           'A_edge':('.946','1.014','.525','1.792','1.807'),
           'B':('1.17','1.25','.27','1.52','1.71')}
    rows=[]
    def idx(p):
        if p not in rows:rows.append(p)
        return rows.index(p)
    cells={}
    work=[]
    for key,spec in specs.items():
        lo,hi,c,tmin,tau=map(Q,spec)
        fast=[(r,(r-c)/t) for r in (lo,hi) for t in (tmin,tau)]
        if key=='B':
            slow=[(r,(r-c)/t) for r in (lo,hi) for t in (Q('1.76'),Q('1.95'))]
            vs=(lo-c)/Q('1.76')
        else:
            slow=[(r,v) for r in (lo,hi) for v in (Q('.164'),Q('.220'))]
            vs=Q('.220')
        fi,si=([idx(x) for x in g] for g in (fast,slow))
        def gap(t):
            return min(r-t*v for r,v in slow)-max(r-t*v for r,v in fast)
        def pack(p,quick):
            x,y=p
            assert lo<=x<=hi
            if not quick and key!='B':
                assert Q('.164')<=y<=Q('.220')
                return [str(x),str(y),None]
            time=(x-c)/y
            assert (tmin<=time<=tau if quick else Q('1.76')<=time<=Q('1.95'))
            return [str(x),str(y),str(time)]
        mins=min(fast,key=lambda p:p[1])
        maxs=max(slow,key=lambda p:p[1])
        speed_gap=max(Q(0),mins[1]-maxs[1])
        if not speed_gap:maxs=(c+mins[1]*Q('1.76'),mins[1])
        for j,times in enumerate(windows,1):
            a,b=Q(times[0],500),Q(times[-1],500)
            w=(abs(b-tau)+abs(tau-a))/(b-a)
            lb=gap(tau)/(2*w)
            last=max(Q(0),gap(b))/2
            dV=gap(tau)/(tau-(a+b)/2)
            unconstrained=c+tau*(vs+dV)
            rf=min(hi,max(lo,unconstrained))
            vf=(rf-c)/tau
            delta=[rf-lo-(vf-vs)*t for t in (a,b)]
            eps=max(map(abs,delta))/2
            assert eps==max(lb,last)>0
            mixed=(Q('1.17')-Q('1.014'))/(2*(abs(b)+abs(a))/(b-a))
            assert mixed>eps
            name=key+'_W'+str(j)
            cells[name]=dict(steps=times,epsilon=str(eps),ext=str(lb),last_bound=str(last),
                raw_fast_radius=str(unconstrained),clipped=rf!=unconstrained,
                active='last' if last>lb else 'extrapolation',endpoint_d=list(map(str,delta)),
                pair=[pack((rf,vf),True),pack((lo,vs),False)],tau=str(tau),gap_tau=str(gap(tau)),
                abs_weight_sum=str(w),max_abs=str(2*eps),mixed_bound=str(mixed),
                speed_witness=[pack(mins,True),pack(maxs,False)],velocity_coeff=str(2/(b-a)),
                speed_eps=str(speed_gap*(b-a)/4),
                support=[[str(min(v for _,v in g)),str(max(v for _,v in g))] for g in (fast,slow)])
            work.append((name,idx((rf,vf)),idx((lo,vs)),times,fi,si,gap(b),eps))
    assert len(rows)<=36 and len(cells)==12
    check=health()
    with torch.inference_mode():
        args=torch.tensor([[float(r),float(v)] for r,v in rows],dtype=torch.float64,device='cuda')
        time=torch.arange(601,dtype=torch.float64,device='cuda')/500
        pos=args[:,0,None]-args[:,1,None]*time[None,:]
        assert torch.isfinite(pos).all().item()
        float_error=0.0
        for name,k,l,ts,fi,si,exact,eps in work:
            isolation.require_available()
            sl=slice(ts[0],ts[-1]+1)
            dp=pos[k,sl]-pos[l,sl]
            mid=(pos[k,sl]+pos[l,sl])/2
            ge=pos[si,ts[-1]].min()-pos[fi,ts[-1]].max()
            z=torch.stack([dp[0],dp[-1],dp.abs().max(),(mid-pos[k,sl]).abs().max(),
                           (mid-pos[l,sl]).abs().max(),ge]).tolist()
            ref=[*map(Q,cells[name]['endpoint_d']),2*eps,eps,eps,exact]
            err=max(abs(f-float(q)) for f,q in zip(z,ref))
            assert err<=1e-9
            cells[name]['cuda_check']=dict(first_last=z[:2],max_abs=z[2],common_max_errors=z[3:5],
                last_separation=z[5],max_error=err,steps=dp.numel())
            float_error=max(float_error,err)
        torch.cuda.synchronize()
    finish(out,'MAIN','CERTIFIED_LOWER_AND_UPPER',cells=cells,real_rows=0,
           cuda=dict(rows=len(rows),columns=601,dtype=str(pos.dtype),device=torch.cuda.get_device_name(),
                     max_error=float_error,pre=check,peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':run()
