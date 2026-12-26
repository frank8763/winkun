"""T1300. Exact post-seal planar wheel-chord accounting on matched 2 ms rows."""
from t1300_motion import *
EPS=1e-10
A=R/'t1257a_score_continuation'
B=R/'t1257b_array_acceptance'
H=R/'t1282_shared_boundary'
G=R/'t1283_ray_attribution'
def sumrows(x,cold):
    return np.array([math.fsum(t) for t in x.T]) if cold else x.sum(0)
def leader(v):
    x=[v[3]+v[4],v[5],v[6]]
    for i,g in enumerate(x):
        if g*v[1]>0 and abs(g)>sum(abs(t) for j,t in enumerate(x) if i!=j)+EPS:return i+1
    return 0
def terms(s,l,p,steer,cold):
    if cold:
        # Chords of projected vehicle points in the starting body frame.
        rot=np.exp(1j*p)-1
        move=s+1j*l
        rear=(move-.3*rot).imag
        ee=[];ww=[];geom=p-rot.imag
        for side,y in enumerate((.27,-.27)):
            a=steer[:,side];t=np.tan(a);w=.60+y*t
            assert np.min(w)>1e-9 and np.cos(a).min()>0
            z=move+(.3+1j*y)*rot
            ee.append((z*np.exp(-1j*a)).imag/(2*w*np.cos(a)))
            ww.append(.5/w)
            geom=geom-(y-.3*t)*rot.real/(2*w)
        return np.column_stack([*ee,-rear*(ww[0]+ww[1]),geom,rear])
    y=np.array([.27,-.27]);c=np.cos(steer);t=np.sin(steer)/c;w=.60+y*t
    assert np.min(w)>1e-9 and c.min()>0
    turn=np.sin(p)[:,None];cm=-2*np.sin(p[:,None]*.5)**2
    fwd=s[:,None]+.30*cm-y*turn
    lat=l[:,None]+.30*turn+y*cm
    rear=l-.30*turn[:,0]
    geom=p-turn[:,0]-(cm*(y-.30*t)/w).mean(1)
    return np.column_stack([.5*(lat-fwd*t)/w,-rear*(1/w).mean(1),geom,rear])
def breakdown(out,role,spans,ref,ix,truth,basepred,candidate,focus):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    def read(home,name):return np.load(home/(name+'.npy'),mmap_mode='r')
    measured=read(A if cold else B,role+'_MEASURED')
    starts=load(B/(role+'.json'))['data']['arms']
    coords=read(H,tag+'_DELTA');anchor=load(H/(tag+'.json'))['data']['arms']
    actual=load(G/(role+'.json'))['data']['arms'];parts=read(G,role+'_PARTS')
    predicted=read(out,tag+'_YAW')
    prior=read(C,role+'_YAW_PARTS')
    trace=read(I,tag+'_TRACE');iref=load(I/(tag+'.json'))['records']
    assert prior.shape==(497500,10)
    assert measured.shape==(547521,6)
    def one(n):
        i=spans[n];L=100*len(i);o,m=ref[n];s=anchor[n]['start'];j=starts[n]['start'];N=actual[n]['length']
        assert starts[n]['ends'][2]==N and L<N<=L+100 and len(i)<=m
        if not L:return None
        assert np.array_equal(ix[i],o+np.arange(len(i))) and (parts[s:s+L,17]>=0).all()
        x=coords[s:s+L,3:6]-parts[s:s+L,25:28]
        th=arc(x[:,2],cold)
        assert abs(arc(th[99::100]-truth[i,2],cold)).max()<1e-9 and abs(x[99::100,:2]-truth[i,:2]).max()<1e-9
        st,lt,pt=chord(np.vstack(([0.,0.],x[:,:2])),np.r_[0.,th],cold)
        p=predicted[o*100:o*100+L];base,po,so,lo,dl,dr,q,delta=p.T
        index=iref[n]['start'];assert iref[n]['length']==(m+1)*100
        old=terms(so,lo,po,trace[index:index+L][:,[7,9]],cold)
        real=terms(st,lt,pt,measured[j:j+L,4:6],cold)
        diff=real-old
        prev=prior[i[0]*100:i[0]*100+L]
        assert np.max(abs(prev[:,0]-(pt-base)))<1e-9 and np.max(abs(prev[:,7]-q))<1e-9
        r=prev[:,6]
        d=np.column_stack([pt-base,r,delta,diff[:,:4],q,dl/.30,dr/.30,(lt-lo)/.30,diff[:,4]/.30,prev[:,1:6].sum(1)])
        assert d.shape==(L,13) and abs(r-d[:,3:7].sum(1)).max()<1e-9
        assert np.max(abs(d[:,0]-d[:,12]-r))<1e-9
        if cold:beats=np.array([sumrows(row,True) for row in d.reshape(-1,100,13)])
        else:beats=d.reshape(-1,100,13).sum(1)
        cum=beats.cumsum(0)
        assert abs(arc(truth[i,2]-basepred[i,2],cold)-cum[:,0]).max()<1e-9
        assert abs(arc(truth[i,2]-candidate[i,2],cold)-(cum[:,0]-cum[:,2])).max()<1e-9
        return d,beats,cum
    ns=sorted((n for n in spans if len(spans[n])),key=lambda n:spans[n][0])
    rows=poolmap(ns,one,out)
    assert np.array_equal(np.concatenate([spans[n] for n in ns]),np.arange(4975))
    data,beats,cum=[np.vstack(x) for x in zip(*rows)]
    assert data.shape==(497500,13)
    def describe(ids):
        t=cum[ids];e=t[:,0];h=e-t[:,2]
        ok=(e*t[:,2]>0)&(abs(h)<=abs(e)/2)
        lead=np.bincount([leader(y) for y in t],minlength=4)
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
          halves=data.reshape(-1,2,50,13)[ii].sum(2).tolist(),cumulative=cum[ii].tolist())
    special=cases['B'];assert special['beat']==7 and special['label']==2219 and cases['A']['label']==3240
    test=[]
    for beat in (4,5):
        v=special['segments'][beat-2];test.append(leader(v))
    return dict(all=describe(np.arange(4975)),cases=cases,closure=float(abs(data[:,1]-data[:,3:7].sum(1)).max()),
        reconstruction=float(abs(data[:,0]-data[:,12]-data[:,1]).max()),B4_leads=test,
        columns='T-I rT-rO estimate left right rear geometry Q-O dl_QO/.30 dr_QO/.30 dl_TO/.30 dr_TO/.30 other_T99 (rad or m/m)',
        labels_clock='100 steps per T1288 label, first segment ends at observation beat 2',
        new_steer_measured=False),save(out,role+'_YAW_PARTS',data)
