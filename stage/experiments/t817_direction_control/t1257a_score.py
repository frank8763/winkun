"""Sealed train-only evaluation. H is an observation-driven readout, never a vehicle intervention."""
from t1178_control import *
from t1240_response import resource
from t1243_score import cards
from t1243_geometry import hit,first
from t1252_score import gpu_truth
from t1250_clock import cross
from t1253_shape import sources,path,mmap
from t1257_shape import P,J,save
import numpy as np, math
Y=R/'t1255_tilt_prefix'
X=R/'t1256_lateral_prefix'
from t1243_geometry import geometry
from t1243_score import decode as native
from t1240_response import M
from t1257_score import audit,order,collect
from typing import NamedTuple
O=R/'t1257_steer_transfer'
A=R/'t1253_drift_onset'
class Log(NamedTuple):
    N:int
    event:str
    real:np.ndarray
    geom:np.ndarray
    archive:int
    probes:int

def fixture():
    g=np.asarray([[[50.,0.],[70.,2.]],[[49.9,0.],[65.,2.]]])
    tmp=Log(N=2,event='none',real=np.zeros((3,13)),geom=g,archive=2,probes=1)
    assert tmp.geom.shape==(tmp.N,2,2) and tmp.real.shape==(tmp.N+1,13)
    assert first(tmp.geom[:,:,0]<50.,True)==[2,0] and hit(tmp.geom[:,:,0],False)==['none',0]
    return True

def decode(jobs,cold,out):
    assert (out/'CHECK_INTERFACE.json').is_file()
    if not cold:
        result={}
        for j,job in enumerate(jobs):
            if j%5==0:resource(out)
            _,n,N,evt,q,w,surface,gaps,_=native(job,False)
            result[n]=(N,evt,q,surface,gaps,w)
        return result
    ref=load(A/'INDEPENDENT.json')['data']['arms']
    idx=load(O/'FORECAST.json')['index'];p=load(P/'FORECAST.json')['records']
    delta=mmap(A/'INDEPENDENT_SERIES.npy')
    source=sources('FORECAST')[2];model=load(M)
    result={}
    for j,job in enumerate(jobs):
        if j%5==0:resource(out)
        i,n,N,evt,q,w,_,_,_=native(job,True)
        t=ref[n];K=t['L'];pos=t['start'];assert t['N']==N and t['actual']==evt and len(q)==N+1
        geo=np.full((N,2,2),-1.)
        geo[:K,:,0]=source[i,:K,:,0]-delta[pos:pos+K,:,8]
        assert hit(geo[:K,:,0],True)==t['events'][3] and first(geo[:K,:,0]<50.,True)==t['first50'][3]
        if N>K:geo[K:]=geometry(q[K:N],w[K:N],model,None)
        tick=first(geo[:,:,0]<50.,True)
        probes=sorted({x-1 for x in tick+idx[n]['case']['first50']+p[n]['case']['first50'] if 0<x<=K})
        if probes:
            check=geometry(q[probes],w[probes],model,None)
            assert np.max(abs(check[:,:,0]-geo[probes,:,0]))<1.e-9
            geo[probes,:,1]=check[:,:,1]
        result[n]=Log(N=N,event=evt,real=q,geom=geo,archive=K,probes=len(probes))
    return result

def arm(n,v,p,r,raw,tr,prev,qt,cold):
    N,evt,real,geo=raw.N,raw.event,raw.real,raw.geom
    assert N==r['actual']==len(geo) and evt==r['event']
    new=v['case'];T=p['stop'];U=new['stop'];L=min(T,U,N);m=min(L,200)
    assert 0<L<=len(qt) and len(tr)==v['length'] and len(prev)==T
    old=prev.min(2)
    assert hit(old,cold)==[p['event'],T if p['event']!='none' else 0]
    assert first(old<50.,cold)==p['first50']
    assert hit(tr[:U,:2],cold)==[new['event'],U if new['event']!='none' else 0]
    assert first(tr[:U,:2]<50.,cold)==new['first50']
    ev=[p['event'],new['event'],evt];ends=[T,U,N]
    full=[p['first50'],new['first50'],first(geo[:,:,0]<50.,cold)]
    measured=hit(geo[:,:,0],cold)
    native=[evt,N if evt!='none' else 0]
    common=[first(g[:L]<50.,cold) for g in (old,tr[:,:2],geo[:,:,0])]
    role=[hit(g[:L],cold) for g in (old,tr[:,:2],geo[:,:,0])]
    safety=[p['safe'],new['safe'],r['safe']]
    real_steer=real[:-1,[7,9]]
    base=qt[:,[7,9]];test=tr[:,4:6]
    residual=np.stack([base[:m],test[:m]])-real_steer[:m]
    if cold:sae=[[math.fsum(abs(v) for v in side) for side in z.T] for z in residual]
    else:sae=abs(residual).sum(1).tolist()
    assert np.max(abs(test[:1]-base[:1]))<1e-9
    if L>200:assert np.max(abs(test[200:L]-base[200:L]))<1e-9
    rows={}
    for side,key in enumerate(('front','rear')):
        hits=[w[side] for w in full]
        times=sorted({j for j in hits if j and j<=L})
        if len(set(hits))>1:
            for j in times:
                a=j-1;assert min(geo[a,:,1])>=0.
                rows[key+str(j)]=dict(step=j,who=side,mm=[float(old[a,side]),float(tr[a,side]),float(geo[a,side,0])],
                    part=[int(prev[a,side].argmin()),int(tr[a,side+2]),int(geo[a,side,1])],
                    steer_mrad=(1000*np.stack((base[a],test[a],real_steer[a]))).tolist(),
                    error_mrad=(1000*(np.stack((base[a],test[a]))-real_steer[a])).tolist())
    d=dict(valid=True,k=v['k'],ends=ends,events=ev,first50=full,common_first=common,common_events=role,L=L,
        same_clock=[(ev[i],ends[i])==(evt,N) for i in range(2)],
        safe=safety,projected=measured,projection_matches=measured==native,
        measured_clear=not any(full[2]) and evt=='none',mm=[p['mm'],new['mm'],r['mm']],G=[p['G'],new['G']],
        m=m,sae_rad=sae,points=rows,b_rad=v['b_rad'],recomputed=v['recomputed'])
    arr=np.column_stack([geo[:,:,0],geo[:,:,1],real_steer])
    return d,arr

def score(src,out,cold,parallel):
    name='INDEPENDENT' if cold else 'MAIN';tag='FORECAST' if cold else 'MAIN_FORECAST'
    verify(load(O/'SEAL.json')['files'])
    book=cards(src);index=load(O/(tag+'.json'))['index']
    old=load(P/(name+'.json'))['data'];fc=load(P/(tag+'.json'))['records']
    off0=load(X/(tag+'.json'))['index'];zz=mmap(J/(tag+'_FIVE.npy'))
    pred=mmap(O/(tag+'_TRACE.npy'));banks=sources(tag)
    jobs=[];arms={}
    for n,v in sorted(index.items()):
        k,f=src['tasks'][n];assert v['valid']==old['arms'][n]['valid']==fc[n]['valid']
        if not v['valid']:arms[n]=dict(valid=False);continue
        jobs.append((v['i'],n,k,f,book[n],(18-k)*100))
    assert len(jobs)==610
    rows={n:y for group in parallel(out,name,cold,jobs,True) for n,y in group.items()}
    if not cold:gpu_truth(rows,out)
    ptr=0;ticks=0;tables=[];arch=probes=tail=0
    for j,(i,n,k,*_) in enumerate(jobs):
        if j%30==0:resource(out)
        v=index[n];p=fc[n]['case'];raw=rows.pop(n)
        if not cold:
            assert len(raw)==6
            raw=Log(N=raw[0],event=raw[1],real=raw[2],geom=raw[5],archive=0,probes=0)
        N=raw.N;arch+=raw.archive;probes+=raw.probes;tail+=N-raw.archive
        s=v['start'];u=off0[n]['start'];T=p['stop'];assert T==off0[n]['T']
        qt=path(banks,i,v['index'],v['length'],cold)
        item,arr=arm(n,v,p,old['arms'][n],raw,pred[s:s+v['length']],zz[u:u+T],qt,cold)
        item['start']=ptr;arms[n]=item;tables.append(arr);ptr+=N;ticks+=N+100*k
    assert ticks==907121 and not rows and ptr<=610*1300
    data=dict(arms=arms,ticks=ticks,steps=ptr,versions=['P','H','R'],part_order=['body','RL','RR','FL','FR'])
    for f in ('pairs','registered','squares'):
        data[f]={k:order(v,arms,cold,f=='squares') for k,v in old[f].items()}
    return data,save(out,name+'_MEASURED',np.concatenate(tables)),collect(data,cold),dict(from_archive=arch,probes=probes,tail=tail)

