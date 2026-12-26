"""T1299. After sealing, split angular increments on one matched clock."""
from t1299_motion import *
EPS=1e-10
A=R/'t1257a_score_continuation'
B=R/'t1257b_array_acceptance'
H=R/'t1282_shared_boundary'
G=R/'t1283_ray_attribution'
def sumrows(x,cold):
    return np.array([math.fsum(t) for t in x.T]) if cold else x.sum(0)
def leader(v):
    a=v[0]
    for k in range(1,7):
        if v[k]*a>0 and abs(v[k])>math.fsum(abs(v[j]) for j in range(1,7) if j!=k)+EPS:return k
    return 0
def breakdown(out,role,spans,ref,ix,truth,basepred,candidate,focus):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    def read(home,name):return np.load(home/(name+'.npy'),mmap_mode='r')
    measured=read(A if cold else B,role+'_MEASURED')
    starts=load(B/(role+'.json'))['data']['arms']
    coords=read(H,tag+'_DELTA');anchor=load(H/(tag+'.json'))['data']['arms']
    actual=load(G/(role+'.json'))['data']['arms'];parts=read(G,role+'_PARTS')
    predicted=read(out,tag+'_YAW')
    assert measured.shape==(547521,6)
    def one(n):
        i=spans[n];L=100*len(i);o,m=ref[n];s=anchor[n]['start'];j=starts[n]['start'];N=actual[n]['length']
        assert starts[n]['ends'][2]==N and L<N<=L+100 and len(i)<=m
        if not L:return None
        assert np.array_equal(ix[i],o+np.arange(len(i))) and (parts[s:s+L,17]>=0).all()
        x=coords[s:s+L,3:6]-parts[s:s+L,25:28]
        th=arc(x[:,2],cold)
        assert abs(arc(th[99::100]-truth[i,2],cold)).max()<1e-9 and abs(x[99::100,:2]-truth[i,:2]).max()<1e-9
        t,dy=increments(np.vstack(([0.,0.],x[:,:2])),np.r_[0.,th],cold)
        k=curvature(measured[j:j+L,4:6],cold)
        p=predicted[o*100:o*100+L];a,b,u,l,r,z,dl,dr,q=p.T
        if cold:
            c=(l+r)*.5
            rem=(t-u-z)*c;steer=t[:,None]*(k-p[:,3:5])*.5
            physical=(dy-t*k.mean(1))-(b-u*c)
            d=np.column_stack([dy-a,b-a,dl+dr,rem,steer,physical,q,dl,dr])
        else:
            sides=p[:,3:5]/2;kt=k/2
            op=sides*u[:,None];expected=t[:,None]*sides;real=t[:,None]*kt
            response=z[:,None]*sides
            resid=(dy-b)-(real-op).sum(1)
            d=np.column_stack([dy-a,b-a,response.sum(1),(expected-op-response).sum(1),real-expected,resid,q,response])
        assert d.shape==(L,10) and abs(d[:,0]-d[:,1:7].sum(1)).max()<1e-9
        if cold:beats=np.array([sumrows(row,True) for row in d.reshape(-1,100,10)])
        else:beats=d.reshape(-1,100,10).sum(1)
        cum=beats.cumsum(0)
        assert abs(arc(truth[i,2]-basepred[i,2],cold)-cum[:,0]).max()<1e-9
        assert abs(arc(truth[i,2]-candidate[i,2],cold)-(cum[:,0]-cum[:,2])).max()<1e-9
        return d,beats,cum
    ns=sorted((n for n in spans if len(spans[n])),key=lambda n:spans[n][0])
    rows=poolmap(ns,one,out)
    assert np.array_equal(np.concatenate([spans[n] for n in ns]),np.arange(4975))
    data,beats,cum=[np.vstack(x) for x in zip(*rows)]
    assert data.shape==(497500,10)
    def describe(ids):
        t=cum[ids];e=t[:,0];h=e-t[:,2]
        ok=(e*t[:,2]>0)&(abs(h)<=abs(e)/2)
        lead=np.bincount([leader(y) for y in t],minlength=7)
        return dict(n=len(e),mae=[float(abs(v).mean()) for v in (e,h)],half=int(ok.sum()),
                    gain=int((abs(h)+EPS<abs(e)).sum()),loss=int((abs(e)+EPS<abs(h)).sum()),leaders=lead.tolist())
    cases={}
    for key,(n,i) in focus.items():
        ids=spans[n];assert i in ids
        ii=ids[ids<=i];seg=beats[ii];t=cum[i];e=float(t[0]);h=e-float(t[2])
        first=np.flatnonzero(abs(cum[ii,0])>EPS)
        cases[key]=dict(label=int(i),name=n,beat=len(ii)+1,leader=leader(t),totals=t.tolist(),
          first_error=int(first[0])+2 if len(first) else None,peak=int(np.argmax(abs(seg[:,0])))+2,
          same_half=bool(e*t[2]>0 and abs(h)<=abs(e)/2),after=h,segments=seg.tolist(),
          halves=data.reshape(-1,2,50,10)[ii].sum(2).tolist(),cumulative=cum[ii].tolist())
    special=cases['B'];assert special['beat']==7 and special['label']==2219 and cases['A']['label']==3240
    return dict(all=describe(np.arange(4975)),cases=cases,closure=float(abs(data[:,0]-data[:,1:7].sum(1)).max()),
        columns='truth_minus_I old_minus_I z_k remaining_long L R residual Q_delta z_kL_half z_kR_half (rad)',
        labels_clock='100 steps per T1288 label in order, first segment ends at observation beat 2',
        new_steer_measured=False),save(out,role+'_YAW_PARTS',data)
