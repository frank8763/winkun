"""CPU audit: chronological and reverse telescopes in every inherited subset."""
from t1198_sources import *
from t1198_cold import features
def quat(y,r,p):
    e=np.exp(.5j*y);s=np.sin(r*.5);c=np.cos(r*.5)
    a=(np.cos(.5*p)*c-1j*np.sin(.5*p)*s)*e
    b=(np.cos(.5*p)*s+1j*np.sin(.5*p)*c)*e
    return np.stack((a.real,b.real,b.imag,a.imag),-1)
def local(q):
    w,x,y,z=q[:,3:7].T.copy()
    a=math.atan2(2*(w[0]*z[0]+x[0]*y[0]),1-2*(y[0]**2+z[0]**2))
    root=complex(*q[0,:2]);phase=cmath.rect(1,-a)
    pos=(q[:,0]+1j*q[:,1]-root)*phase
    q[:,0]=pos.real;q[:,1]=pos.imag
    h=cmath.rect(1,-a/2)
    b=(w+1j*z)*h;c=(x+1j*y)*h
    q[:,3:7]=np.column_stack([b.real,c.real,c.imag,b.imag])
    return root,phase
def close(a,b):
    assert np.max(np.abs(np.asarray(a)-np.asarray(b)))<=1e-9
def attribute(raw,rows,names,X,Y,D,people,G,end,model):
    geometry,=pure('t1182_cold.py',['geometry'])
    for axis,key,start,width in [(2,'yaw',0,3),(3,'tilt',6,4)]:
        sub=np.array([m for m in range(256) if not (m&(1<<axis))])
        wt=np.array([1/(8*math.comb(7,int(m).bit_count())) for m in sub])
        flag=[(sub&(1<<j))!=0 for j in range(8)]
        for size in range(1,5):
            ids=[i for i,n in enumerate(names) if len(rows[n]['beats'])==size]
            K=size+int(axis==3)
            for l in range(0,len(ids),24):
                if l%96==0:health()
                ind=np.asarray(ids[l:l+24]);N=len(ind)
                a=X[ind,None];b=Y[ind,None];d=D[ind]
                q=np.where(flag[3][None,:,None],b,a)
                for j in (0,1,7,8,9,10,11,12):
                    bit=j if j<=1 else (4 if j in [7,9] else 5)
                    q[:,:,j]=np.where(flag[bit],b[:,:,j],a[:,:,j])
                p=people[ind]
                centers=np.where(flag[6],p[:,:,1,None],p[:,:,0,None])+np.where(flag[7],p[:,:,3,None],p[:,:,2,None])
                # D contains real angles, predicted angles, initial tilt error and beat deltas.
                base=np.where(np.stack((flag[2],flag[3],flag[3]),-1)[None],d[:,1,None],d[:,0,None])
                inc=d[:,3:3+size,:].copy() if axis==2 else d[:,2:3+size,:].copy()
                if axis==2:inc[:,:,1:]=0
                else:inc[:,:,0]=0
                for rev in range(2):
                    lo=start+rev*width
                    work=inc[:,::-1] if rev else inc
                    if K>1:
                        middle=base[:,None]+np.cumsum(work,axis=1)[:,:-1,None]
                        mat=np.broadcast_to(q[:,None],(N,K-1,128,13)).copy()
                        mat[:,:,:,3:7]=quat(*np.moveaxis(middle,-1,0))
                        states=np.broadcast_to(mat[:,None],(N,2,K-1,128,13)).reshape(-1,13)
                        pc=np.broadcast_to(centers[:,:,None,:],(N,2,K-1,128)).ravel()
                        geom=geometry(states,np.column_stack((pc.real,pc.imag)),.22,model)
                        raw[ind,:,lo:lo+K-1,:]=geom.min(1).reshape(N,2,K-1,128)
                    u=G[ind][:,:,sub];v=G[ind][:,:,sub+(1<<axis)]
                    seq=np.concatenate((u[:,:,None],raw[ind,:,lo:lo+K-1],v[:,:,None]),2)
                    part=np.sum(np.diff(seq,axis=2)*wt,axis=3)
                    if rev:part=part[:,:,::-1]
                    for i,t in enumerate(ind):
                        name=names[t]
                        for j,who in enumerate(['front','rear']):
                            val=part[i,j];close(math.fsum(val),end[name][who]['phi'][axis])
                            pos=rows[name][who].setdefault(key,[])
                            pos.append(val.tolist())
                            if rev:
                                prev=np.array(pos[0]);pos.extend([((prev+val)/2).tolist(),(prev-val).tolist()])
def run():
    out=start('INDEPENDENT')
    f,z,poses,model,paths,cards,end,G,scores,blocks=evidence(out,'INDEPENDENT')
    names=f['order'];rows={};X=[];Y=[];D=np.zeros((572,7,3));people=[];count=0
    for i,n in enumerate(names):
        if i%64==0:health()
        car=[];p=[]
        with gzip.open(paths[n]) as fp:
            for j,line in enumerate(fp,1):
                if j<500:continue
                x=json.loads(line);assert x['step']==j
                car.append(x['qpos'][:13])
                if j>500:p.append(x['terms'][0])
        count+=j;T=len(p);v=end[n];m=f['arms'][n];L=m['L']
        assert v['T']==T==j-500 and x['contact']==dict(none=[],rear=['real_circle_obs_1'],front=['real_circle_obs_0'])[v['event']]
        q=np.asarray(car[:-1],float);root,phase=local(q)
        actual=features(q);hat=z[i,:T,:7]
        diff=hat-actual;close(diff[0,4],0.)
        X.append(q[-1]);Y.append(poses[i,T-1])
        D[i,0]=actual[-1,4:];D[i,1]=hat[-1,4:];D[i,2,1:]=diff[0,5:]
        close(quat(*D[i,0]),q[-1,3:7]*np.sign(q[-1,3]))
        close(quat(*D[i,1]),poses[i,T-1,3:7]*np.sign(poses[i,T-1,3]))
        cuts=list(range(0,T-1,100))+[T-1]
        beats=np.diff(diff[cuts],axis=0)
        close(beats[:,4],beats[:,:4]@np.array([-1,1,1,-1])/.54)
        D[i,3:3+len(beats)]=beats[:,4:]
        card=cards[n.split('-B')[0]];track=[]
        assert card['split']=='TRAIN' and card['radius'][:2]==[.22,.22]
        for h in range(2):
            o=complex(*card['origin'][h]);b=complex(*card['velocity'][h])
            x0,y0,u,w=m['people'][h]
            track.append([(o+b-root)*phase,complex(x0,y0),b*T/500*phase,complex(u,w)*T/500])
        people.append(track)
        err=[math.fsum(z[i,j:min(j+100,L),7])-math.fsum(p[j:j+100]) for j in range(0,400,100)]
        v0=scores['arms'][n]
        close([math.fsum(p),math.fsum(err),m['Q']],[v0['truth'][0],v0['terms'][0]-v0['truth'][0],v0['q'][3]])
        rows[n]=dict(T=T,L=L,event=v['event'],fold=v['fold'],beats=beats.tolist(),tilt0=diff[0,5:].tolist(),
                     progress=err,front={},rear={})
    raw=np.zeros((572,2,14,128))
    attribute(raw,rows,names,np.stack(X),np.stack(Y),D,np.array(people),G,end,model)
    pairs={};inter={}
    for k,ns in blocks.items():
        for s in SIDES:
            lo,hi=[ns[int(j)] for j in s];key=k+':'+s
            val=scores['pairs'][key];pred=f['pairs'][key]
            pieces=[b-a for a,b in zip(rows[lo]['progress'],rows[hi]['progress'])]
            remain=pred-val['G']-math.fsum(pieces)
            close([pred,pred-math.fsum(pieces)],[val['q'][3],val['exactP'][3]])
            pairs[key]=[val['G'],pred,*pieces,remain]
        t=[b-a for a,b in zip(pairs[k+':01'],pairs[k+':23'])]
        ref=scores['inter'][k]
        close([t[0],t[1],t[1]-sum(t[2:6])],[ref['G'],ref['q'][3],ref['exactP'][3]])
        inter[k]=t
    done(out,'INDEPENDENT',raw,rows,pairs,inter,count)
if __name__=='__main__':run()
