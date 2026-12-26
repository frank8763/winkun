"""Endpoint audit using scalar event parsing, complex local frames and subset enumeration."""
from t1197_sources import *
def yaw(q):
    w,x,y,z=np.moveaxis(q[...,3:7],-1,0)
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
def spin(q,d):
    u=np.exp(.5j*d)
    w,x,y,z=np.moveaxis(q[...,3:7],-1,0)
    m=(w+1j*z)*u;n=(x+1j*y)*u
    return np.stack([m.real,n.real,n.imag,m.imag],-1)
def axle(q):
    a=yaw(q);rot=np.exp(1j*a[:-1])
    local=np.diff(q[:,0]+1j*q[:,1])*rot.conj()
    turn=np.angle(np.exp(1j*np.diff(a)))
    arc=.12*np.diff(q[:,11:13],axis=0)
    assert np.abs(arc).max()<.12*math.pi
    slip=arc-local.real[:,None]+turn[:,None]*[.27,-.27]
    row=[math.fsum(col*rot.real) for col in [*arc.T,*slip.T]]+[math.fsum(-local.imag*rot.imag)]
    assert abs(.5*(sum(row[:2])-sum(row[2:4]))+row[4]-q[-1,0])<1e-9
    return np.array(row)
def ranking(rows,field):
    pos=sorted(k for k,r in rows.items() if r['event']=='rear' and r['T']==400)
    neg=sorted(k for k,r in rows.items() if r['event']=='none')
    assert len(pos)==5 and len(neg)==379
    bad={};ties=0;within=0;hist=0
    for k in pos:
        for j in neg:
            a,b=rows[k],rows[j];x,y=a['rear'],b['rear']
            d=x[field]-y[field]
            if d< -1e-10:continue
            same=a['fold']==b['fold'];shared=a['history']==b['history']
            ties+=int(d<=1e-10);within+=int(same);hist+=int(shared)
            pieces=[float(m-n) for m,n in zip(x['phi'],y['phi'])]
            shift=d-(x['pred']-y['pred'])
            actual=x['actual']-y['actual']
            assert abs(actual+math.fsum(pieces)+shift-d)<=1e-9
            bad[k+'|'+j]=dict(actual=actual,delta=d,phi=pieces,time_shift=shift,same_fold=same,same_history=shared)
    return dict(total=len(pos)*len(neg),reversed=len(bad)-ties,ties=ties,within=within,shared=hist,bad=bad)
def run():
    out=start('INDEPENDENT')
    f,pred,d,model,paths,cards,ref=evidence(out,'INDEPENDENT')
    geometry,=pure('t1182_cold.py',['geometry'])
    names=f['order'];rows={};base=[];future=[];points=[];count=0
    for i,n in enumerate(names):
        if i%48==0:health()
        q=[]
        with gzip.open(paths[n]) as fp:
            for j,line in enumerate(fp,1):
                if j<500:continue
                z=json.loads(line);assert z['step']==j
                q.append(z['qpos'][:13])
        T=j-500;count+=j
        v=ref['arms'][n];m=f['arms'][n];ev=v['event']
        assert v['T']==T and 100<T<=400 and (ev!='none' or T==400)
        assert z['contact']==dict(none=[],rear=['real_circle_obs_1'],front=['real_circle_obs_0'])[ev]
        assert (v['forecast_event'],v['forecast_first'])==(m['event'],m['step'])
        assert abs(v['q'][3]-m['Q'])<=1e-9
        q=np.asarray(q[:-1],float);a=float(yaw(q[0]));rot=cmath.rect(1,-a)
        org=complex(*q[0,:2]);p=(q[:,0]+1j*q[:,1]-org)*rot
        q[:,0]=p.real;q[:,1]=p.imag;q[:,3:7]=spin(q,-a)
        pr=pred[i,:T]
        base.append(q[-1]);future.append(pr[-1])
        card=cards[n.split('-B')[0]]
        assert card['split']=='TRAIN' and card['radius'][:2]==[.22,.22]
        for role in range(2):
            o=complex(*card['origin'][role]);vel=complex(*card['velocity'][role])
            x,y,u,w=m['people'][role]
            points.append([(o+vel-org)*rot,complex(x,y),vel*rot*T/500,complex(u,w)*T/500])
        rows[n]=dict(event=ev,T=T,forecast=m['event'],step=m['step'],fold=m['fold'],history=m['input'][0],
                     axle=(axle(pr)-axle(q)).tolist(),xy=(pr[-1,:2]-q[-1,:2]).tolist())
    q0=np.repeat(np.stack(base),2,axis=0);q1=np.repeat(np.stack(future),2,axis=0)
    people=np.asarray(points)
    grid=np.arange(256);sel=[(grid&(1<<i))!=0 for i in range(8)]
    gaps=[];parts=[]
    for j in range(0,len(q0),96):
        health()
        x=q0[j:j+96,None];y=q1[j:j+96,None]
        batch=np.broadcast_to(x,(len(x),256,13)).copy()
        batch[:,:,0]=np.where(sel[0],y[:,:,0],x[:,:,0])
        batch[:,:,1]=np.where(sel[1],y[:,:,1],x[:,:,1])
        attitude=np.where(sel[3][None,:,None],y,x)
        batch[:,:,3:7]=spin(attitude,np.where(sel[2],yaw(y),yaw(x))-yaw(attitude))
        for col in range(7,13):batch[:,:,col]=np.where(sel[4 if col in (7,9) else 5],y[:,:,col],x[:,:,col])
        a,b,c,e=people[j:j+96].T
        centers=np.where(sel[6],b[:,None],a[:,None])+np.where(sel[7],e[:,None],c[:,None])
        res=geometry(batch.reshape(-1,13),np.stack((centers.real,centers.imag),2).reshape(-1,2),.22,model).reshape(len(x),256,5)
        gaps.append(res.min(2));parts.append(res[:,[0,-1]])
    G=np.vstack(gaps).reshape(572,2,256)
    endpoints=np.concatenate(parts).reshape(572,2,2,5)
    for i,n in enumerate(names):
        T=rows[n]['T'];m=f['arms'][n]
        for role,key in enumerate(['front','rear']):
            w=G[i,role];actual=float(w[0]);estimated=float(w[-1])
            assert abs(estimated-d[i,T-1,role])<=1e-9
            phi=[];peak=[]
            for bit in range(8):
                b=1<<bit
                added=[(w[u+b]-w[u],u.bit_count()) for u in range(256) if not u&b]
                phi.append(math.fsum(delta/(8*math.comb(7,size)) for delta,size in added))
                peak.append(float(max(abs(delta) for delta,_ in added)))
            assert abs(math.fsum(phi)-estimated+actual)<=1e-9
            rows[n][key]=dict(actual=actual,pred=estimated,minimum=m['minimum'][role],phi=phi,peak=peak,
                     parts=[PART[int(np.argmin(v))] for v in endpoints[i,role]],component_gaps=endpoints[i,role].tolist())
    done(out,'INDEPENDENT',rows,G,{k:ranking(rows,k) for k in ['pred','minimum']},count)
if __name__=='__main__':run()
