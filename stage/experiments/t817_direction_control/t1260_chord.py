"""One observation-only readout from two frozen model forecasts. No native labels."""
from t1178_control import *
from t1240_response import resource,extract,M
from t1243_geometry import yaw,orient,forward,geometry
from t1253_shape import sources,path,mmap
from t1246_cross import save
from t1259_inertia import readout,cuda,P,B,split,cross
import numpy as np,math
I=R/'t1259_inertia_projection'

def chord(p,z,cold):
    assert p.shape==z.shape and len(p)%100==1 and p.shape[1]==13
    result=z.copy()
    if cold:
        from t1179_cold import ang
        residual=np.asarray([[b[0]-a[0],b[1]-a[1],math.remainder(ang(b)-ang(a),math.tau)]
                             for a,b in zip(p[::100],z[::100])])
        t=np.arange(len(p));knots=t[::100]
        line=np.column_stack([np.interp(t,knots,col) for col in residual.T])
        result[:,:2]-=line[:,:2]
        result[:,3:7]=orient(z,-line[:,2],True)
    else:
        a=z[::100];b=p[::100]
        phi=yaw(a)-yaw(b)
        residual=np.column_stack([a[:,:2]-b[:,:2],np.arctan2(np.sin(phi),np.cos(phi))])
        w=np.arange(100)[None,:,None]*.01
        between=(1-w)*residual[:-1,None,:]+w*residual[1:,None,:]
        delta=np.vstack([between.reshape(-1,3),residual[-1]])
        result[:,:2]=z[:,:2]-delta[:,:2]
        result[:,3:7]=orient(z,-delta[:,2],False)
    assert abs(residual[:,2]).max()<math.pi/2
    assert np.allclose(np.linalg.norm(result[:,3:7],axis=1),1,rtol=0,atol=1e-10)
    assert np.array_equal(result[:,[2,7,8,9,10,11,12]],z[:,[2,7,8,9,10,11,12]])
    errors=[float(abs(result[::100,:2]-p[::100,:2]).max()),float(abs(yaw(result[::100])-yaw(p[::100])).max())]
    assert max(errors)<1.e-9
    return result,errors

def fixtures(cold):
    from t1260_decompose import share
    r=np.zeros((201,13));r[:,3]=1
    t=np.arange(201)/100.
    cases=[]
    for bend in (False,True):
        i=r.copy();i[:,0]=.4*t;i[:,1]=-.03*t
        i[:,3:7]=orient(i,.01*t,cold)
        if bend:i[50,0]+=.012
        v,err=chord(r,i,cold)
        expected=r.copy()
        if bend:expected[50,0]=.012
        assert abs(v-expected).max()<1.e-10
        cases.append([v[50,0].item(),err])
    m=np.arange(256)
    a=sum((j+1)*((m>>j)&1) for j in range(8))+4*((m&3)==3)
    values=share(a[None].astype(float),cold)
    assert np.max(abs(values-[3,4,3,4,5,6,7,8]))<1.e-10
    return [cases,values.tolist()]

def worker(jobs,cold,out):
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    banks=sources(tag);trace=mmap(I/(tag+'_TRACE.npy'))
    geo=load(M);answers={}
    for ix,(n,k,f,ids,actions,people,i,index,s,last) in enumerate(jobs):
        if ix%5==0:resource(out)
        with (ROOT/f/'decisions.jsonl').open('rb') as stream:seq,act,hashes=extract(stream,k,cold)
        assert hashes==ids and act.astype('f4').tolist()==actions[0] and len(actions)==18-k
        L=(18-k)*100
        p=path(banks,i,index,L+1,cold)
        z=np.vstack((trace[s:s+L,:13],last))
        assert np.allclose(np.linalg.norm(p[:,3:7],axis=1),1.,rtol=0,atol=1.e-10)
        q,err=chord(p,z,cold)
        human=forward(people,L,cold)
        job=(q,human,10*seq[-1,51:53],seq[-1,117:119],actions,err)
        answers[n]=readout(job,geometry(q[:-1],human,geo,None),True) if cold else job
    return answers

def forecast(src,out,role,parallel):
    cold=role=='FORECAST';old=load(P/(role+'.json'));people=load(B/(role+'.json'))
    assert not old['labels_read'] and not people['labels_read']
    verify(old['arrays']);verify(people['arrays'])
    inner=load(I/(role+'.json'))
    assert not inner['labels_read']
    verify(inner['arrays'])
    jobs=[];records={};ys={}
    for n,(k,f) in sorted(src['tasks'].items()):
        v=old['records'][n];r=people['predictions'][n]
        assert v['ids']==r['ids'] and v['k']==k
        records[n]=dict(valid=v['valid'],k=k,ids=v['ids'])
        t=inner['records'][n]
        assert t['valid']==v['valid'] and t['ids']==v['ids'] and t['k']==k
        if v['valid']:
            assert v['i']==t['i'] and t['length']==(18-k)*100
            assert v['i']==len(jobs) and people['order'][v['i']]==n
            jobs.append((n,k,f,v['ids'],v['actions'],r['people'],v['i'],v['index'],t['start'],t['last']))
    assert len(jobs)==610
    rows={n:v for pack in parallel(out,role,cold,jobs) for n,v in pack.items()}
    if not cold:cuda(rows,out)
    trace=np.empty((738400,17));pos=0
    for i,(n,k,*_) in enumerate(jobs):
        case,y,tr,notes,last=rows.pop(n);L=len(tr)
        assert L==100*(18-k) and len(notes)==2 and len(y)==case['stop']
        records[n].update(case=case,start=pos,length=L,i=i,end_error=notes,last=last)
        trace[pos:pos+L]=tr;pos+=L;ys[n]=y
    assert not rows and pos==len(trace)
    def pair(v):
        a,b=v['names'];d=dict(valid=v['valid'],names=v['names'],complete=v['complete'])
        if v['valid']:d['new']=split(records[a]['case'],records[b]['case'],ys[a],ys[b],cold)
        return d
    obj={f:{k:pair(v) for k,v in old[f].items()} for f in ('orders','registered')}
    squares={}
    for key,v in old['squares'].items():
        ns=v['names'];u=squares[key]=dict(valid=v['valid'],names=ns)
        if v['valid']:
            assert len({(records[n]['k'],records[n]['ids'][0]) for n in ns})==1
            u['new']=cross([records[n]['case']['G'] for n in ns],cold)
    return dict(**obj,squares=squares,records=records,arrays=save(out,role+'_TRACE',trace),
       columns=['pre_qpos_0_to_12','front_mm','rear_mm','front_part','rear_part'],labels_read=False,
       steps=0,forecast_steps=pos,queries=0,frames=pos//100)
