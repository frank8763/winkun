"""One causal correction to steering readout. No trajectory labels or parameter optimization."""
from t1178_control import *
from t1240_response import resource,extract,M
from t1243_geometry import geometry,forward,first,hit
from t1253_shape import sources,path,mmap
from t1246_cross import save
import math,numpy as np
B=R/'t1245_history_slip'
P=R/'t1252_scan_clock'
J=R/'t1254_yaw_joint'
def amplitudes(seq,act,innov,model,cold):
    commands=np.vstack([seq[1:,117:119],act]).astype('f4').astype(float)
    limits=dict(wheel=5.,steer=math.radians(25),ctrl=model['actuator_ctrlrange'][:4])
    e=np.asarray(innov)[1:,3:5]
    assert e.shape==(5,2) and seq.shape==(6,120)
    if cold:
        from t1091_r1_cold import action
        xs=[[],[]]
        for row,u in zip(seq,commands):
            physical,_,target,_=action(u.tolist(),limits)
            for side in range(2):
                xs[side].append([target[side]-.5*row[113+side],.2*3.*row[115+side],
                    .2*.12/.60*physical[0]*math.tan(physical[1])])
        results=[];weights=[]
        def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
        for j,z in enumerate(xs):
            den=math.fsum(dot(x,x) for x in z)
            v=[dot(x,z[-1])/den if den else 0. for x in z[:5]]
            weights.append(v);results.append(dot(v,e[:,j]))
        w=np.array(weights);b=np.array(results)
    else:
        from t1091_r1_exporter import transform,physical
        controls=[physical(u.tolist(),limits) for u in commands]
        target=np.asarray([transform(o,limits)[1][:2] for o in controls])
        velocity,angle=np.asarray(controls).T
        curve=.04*velocity*np.tan(angle)
        z=np.stack([target-.5*seq[:,113:115],.6*seq[:,115:117],np.broadcast_to(curve[:,None],(6,2))],axis=-1)
        den=(z*z).sum((0,2))
        products=np.einsum('ijk,jk->ji',z[:5],z[5])
        w=np.divide(products,den[:,None],out=np.zeros_like(products),where=den[:,None]!=0.)
        b=(w*e.T).sum(1)
    assert np.max(np.linalg.norm(w,axis=1))<=.5+1e-12 and np.isfinite(b).all()
    return b,w

def adjust(q,b,model,cold):
    z=q.copy()
    before=q[:200,[7,9]]
    limits=np.array(model['jnt_range'])[[1,3]]
    if cold:
        for j in range(len(before)):
            u=1.-abs(j-100)/100.
            for k,col in enumerate([7,9]):
                lo,hi=limits[k];x=before[j,k]
                z[j,col]=min(max(x,hi),max(min(x,lo),x+b[k]*(3*u*u-2*u**3)))
    else:
        u=1-np.abs(np.arange(len(before))*.01-1)
        v=before+(u*u*(3-2*u))[:,None]*b[None,:]
        z[:len(before),[7,9]]=np.clip(v,np.minimum(limits[:,0],before),np.maximum(limits[:,1],before))
    assert np.array_equal(z[0],q[0]) and np.array_equal(z[200:],q[200:])
    assert np.array_equal(np.delete(z,[7,9],1),np.delete(q,[7,9],1))
    return z

def fixture(cold):
    model=load(M);out=[]
    for case in range(3):
        seq=np.zeros((6,120));seq[:,117]=-1.
        act=np.array([-1.,0.]);e=np.zeros((6,7));q=np.zeros((202,13))
        if case:
            seq[1:,118]=act[1]=.5
            e[1:,3]=.006;e[1:,4]=-.006
        if case==2:q[:,7]=.53;q[:,9]=-.53
        b,w=amplitudes(seq,act,e,model,cold);y=adjust(q,b,model,cold)
        if case==1:assert abs(b-[.005,-.005]).max()<1e-12 and abs(y[100,[7,9]]-b).max()<1e-12
        else:assert np.array_equal(q,y)
        out.append([b.tolist(),w.tolist(),y[[0,50,100,150,200]][:,[7,9]].tolist()])
    return out

def readout(job,g,cold):
    q,p,goal,prev,actions,base,b,w=job
    e=hit(g[:,:,0],cold);stop=e[1] or len(g)
    f=first(g[:stop,:,0]<50.,cold);mm=g[:stop,:,0].min(0).tolist()
    changed=stop!=base['stop'] or bool(e[1])!=(base['event']!='none')
    if changed:
        from t1252_scan import cold_terms,main_terms
        ten=(cold_terms if cold else main_terms)(q[:stop+1],p[:stop],goal,prev,actions,bool(e[1]))
        terms=[math.fsum(col) for col in ten.T] if cold else ten.sum(0).tolist()
        G=math.fsum(terms)
    else:
        G=base['G'];terms=base['ten']
    case=dict(event=e[0],stop=stop,first50=f,mm=mm,safe=not any(f) and not e[1],G=G,ten=terms)
    trace=np.column_stack((g[:,:,0],g[:,:,1],q[:-1,[7,9]]))
    return dict(b_rad=b.tolist(),weights=w.tolist(),case=case,recomputed=changed),trace

def worker(jobs,cold,out):
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    banks=sources(tag);model=load(M);result={}
    for j,(n,k,f,v,a) in enumerate(jobs):
        if j%6==0:resource(out)
        with (ROOT/f/'decisions.jsonl').open('rb') as stream:seq,act,ids=extract(stream,k,cold)
        assert v['ids']==a['ids']==ids and a['action']==act.tolist()
        assert v['actions'][0]==act.astype('f4').tolist() and len(v['actions'])==18-k
        length=(18-k)*100
        q=path(banks,v['i'],v['index'],length+1,cold)
        assert len(q)==length+1 and np.max(abs((q[:,3:7]**2).sum(1)-1))<1e-9
        b,w=amplitudes(seq,act,a['innovations'],model,cold)
        car=adjust(q,b,model,cold);people=forward(a['people'],length,cold)
        job=(car,people,10*seq[-1,51:53],seq[-1,117:119],v['actions'],v['case'],b,w)
        result[n]=readout(job,geometry(car[:-1],people,model,None),True) if cold else job
    return result

def gpu(rows,out):
    from t1179_main import Device
    dev=Device();model=load(M);names=sorted(rows)
    for start in range(0,len(names),16):
        resource(out);part=names[start:start+16]
        q=np.concatenate([rows[n][0][:-1] for n in part])
        p=np.concatenate([rows[n][1] for n in part])
        g=geometry(q,p,model,dev);offset=0
        for n in part:
            end=offset+len(rows[n][1])
            rows[n]=readout(rows[n],g[offset:end],False);offset=end
        assert offset==len(g)

def forecast(src,out,role,parallel):
    cold=role=='FORECAST';old=load(P/(role+'.json'));prev=load(B/(role+'.json'))
    assert not old['labels_read'] and not prev['labels_read']
    verify(old['arrays']);verify(prev['arrays'])
    jobs=[];idx={}
    for n,(k,f) in sorted(src['tasks'].items()):
        v=old['records'][n];a=prev['predictions'][n]
        assert k==v['k'] and v['ids']==a['ids']
        idx[n]=dict(k=k,ids=v['ids'],valid=v['valid'])
        if not v['valid']:continue
        assert v['i']==len(jobs) and prev['order'][v['i']]==n
        jobs.append((n,k,f,v,a))
    assert len(jobs)==610
    rows={n:y for group in parallel(out,role,cold,jobs) for n,y in group.items()}
    if not cold:gpu(rows,out)
    buf=[];s=0;recomputed=0
    for n,k,_,v,_ in jobs:
        item,tr=rows.pop(n)
        assert tr.shape==((18-k)*100,6)
        idx[n].update(**item,start=s,length=len(tr),i=v['i'],index=v['index'])
        s+=len(tr);buf.append(tr);recomputed+=item['recomputed']
    assert not rows and s==738400
    return dict(index=idx,steps=s,labels_read=False,recomputed=recomputed,
        columns=['front_mm','rear_mm','front_part','rear_part','left_steer_rad','right_steer_rad'],
        arrays=save(out,role+'_TRACE',np.concatenate(buf)))
