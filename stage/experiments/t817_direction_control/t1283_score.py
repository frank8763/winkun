"""T1283: label access only after double sealing, no policy update."""
from t1178_control import *
from t1283_rays import PRE,scene,frozen,scan_cold,scan_main,fixed_cold,fixed_main,save
from t1240_response import resource
from t1243_geometry import local,yaw
from t1243_score import cards
from concurrent.futures import ThreadPoolExecutor
import gzip,itertools,math,queue,numpy as np
FACT=['x','y','yaw','front','rear','beam','role','residual','clock']
COL=FACT+' forward_beam forward_role backward_beam backward_role actual_role actual_beam actual_geom_reward native_reward class temporal_A temporal_P circle_cross rel0x rel0y rel1x rel1y dx dy dyaw_rad active_error'.split()
CAT=['no_return','role_change','beam_change','stable','temporal_A','temporal_P','temporal_both','beam_and_temporal','circle_cross','broad']
def sg(x):return int(x>1e-10)-int(x< -1e-10)
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    tab={}
    for i,(n,k,folder,card) in enumerate(jobs):
        if i%10==0:resource(out)
        start=100*k
        with gzip.open(ROOT/folder/'ticks.jsonl.gz','rb') as fd:
            rows=[json.loads(v) for v in itertools.islice(fd,start-1,None)] if cold else list(map(json.loads,list(fd)[start-1:]))
        assert all(v['step']==j+start and abs(v['time']-(j+start)*.002)<1e-9 for j,v in enumerate(rows))
        L=len(rows)-1
        assert 0<L<=1800-start
        if cold:
            q=np.array([v['qpos'][:7] for v in rows])
            people=np.stack([np.array(o)+np.arange(start+1,start+L+1)[:,None]*.002*np.array(v) for o,v in zip(card['origin'][:2],card['velocity'][:2])],1)
            y=np.array([v['terms'][6] for v in rows[1:]])
        else:
            q=np.asarray([v['qpos'] for v in rows])[:,:7].copy()
            people=np.asarray(card['origin'][:2])[None]+np.arange(start+1,start+L+1)[:,None,None]/500*np.asarray(card['velocity'][:2])[None]
            y=np.array([v['terms'] for v in rows[1:]])[:,6]
        q,people=local(q,people,cold)
        if cold:
            w,i,j,z=q[1:,3:7].T;ang=np.angle(1.-2*(j*j+z*z)+2j*(w*z+i*j))
        else:ang=yaw(q[1:])
        tab[n]=(np.column_stack((q[1:,:2],ang,people.reshape(L,4))),y.copy())
    return tab
def body(q,cold):
    if cold:
        c=q[:,3::2]+1j*q[:,4::2]-(q[:,0]+1j*q[:,1])[:,None]
        w=c*np.exp(-1j*q[:,2:3])-.48
        return np.stack([w.real,w.imag],2).reshape(len(q),4)
    x=q[:,3::2]-q[:,0:1];y=q[:,4::2]-q[:,1:2];c=np.cos(q[:,2:3]);s=np.sin(q[:,2:3])
    return np.stack([x*c+y*s-.48,y*c-x*s],-1).reshape(len(q),4)
def change(v,cold):
    if cold:
        r,b=v[:,4],v[:,5]
        return np.r_[False,(r[1:]>=0)&(r[:-1]==r[1:])&(b[:-1]!=b[1:])]
    diff=np.diff(v[:,4:6],axis=0)
    return np.r_[False,(diff[:,0]==0)&(diff[:,1]!=0)&(v[1:,4]!=-1)]
def make(A,P,a,p,y,w,raw,cold):
    L=len(A);q=np.zeros((len(raw),len(COL)))
    u=q[:L];q[:,13:15]=-1;q[:,17]=-1
    u[:,:7]=w[:,:7];u[:,7]=a[:,6]-y
    q[:,8]=raw[:,10];u[:,8]-=p[:,6]
    u[:,9:13]=w[:,7:];u[:,13:16]=a[:,4:7];u[:,16]=y
    if cold:
        kind=np.select([(a[:,4]<0)|(p[:,4]<0),a[:,4]!=p[:,4],a[:,5]!=p[:,5]],[0,1,2],default=3)
    else:
        kind=np.where((a[:,4]>=0)&(p[:,4]>=0),1+(a[:,4]==p[:,4]).astype(int)*(1+(a[:,5]==p[:,5]).astype(int)),0)
    tA,tP=change(a,cold),change(p,cold)
    border=np.any((a[:,7:9]<0)!=(p[:,7:9]<0),axis=1)
    u[:,17:21]=np.column_stack((kind,tA,tP,border))
    u[:,21:25]=body(P,cold)-body(A,cold);u[:,25:28]=P[:,:3]-A[:,:3]
    u[:,27]=np.arctan2(np.sin(u[:,27]),np.cos(u[:,27]));u[:,28]=p[:,6]-y
    err=raw[:,10].copy();err[:L]-=y
    assert abs(q[:,:9].sum(1)-err).max()<=1e-9 and abs(u[:,:8].sum(1)-u[:,28]).max()<=1e-9
    return q
def reduce_arm(x,L,ref,cold):
    v=x[:L];z=v[:,28];kind=v[:,17];ta,tb,circ=v[:,18:21].T.astype(bool)
    # All masks refer only to active steps. Temporal changes are indexed at the second step.
    masks=[kind==j for j in range(4)]+[ta,tb,ta&tb,(kind==2)&(ta|tb),circ,(kind!=3)|ta|tb]
    if cold:
        def agg(v):return [math.fsum(c) for c in v.T]
        beats=[agg(w) for w in x[:,:9].reshape(-1,100,9)]
        total=[math.fsum(w) for w in zip(*beats)]
        counts=[[int(m.sum()),math.fsum(z[m]),math.fsum(abs(z[m]))] for m in masks]
        bounds=[[math.fsum(np.minimum(0.,-z[m])),math.fsum(np.maximum(0.,-z[m]))] for m in (masks[2],masks[-1])]
        directions=agg(v[:,9:13])
    else:
        beats=x[:,:9].reshape(-1,100,9).sum(1).tolist();total=x[:,:9].sum(0).tolist()
        m=np.array(masks);vals=m@np.column_stack([z,abs(z)])
        counts=[[int(r.sum()),*val] for r,val in zip(m,vals.tolist())]
        bounds=(m[[2,-1]]@np.column_stack([-z.clip(min=0.),-z.clip(max=0.)])).tolist()
        directions=v[:,9:13].sum(0).tolist()
    assert len(beats)==len(ref['beats']) and all(abs(sum(y)-r[6])<=1e-9 for y,r in zip(beats,ref['beats']))
    assert abs(sum(total)-ref['full'][6])<=1e-9 and abs(sum(total[:8])-ref['full'][10])<=1e-9
    assert sum(row[0] for row in counts[:4])==L and abs(sum(row[1] for row in counts[:4])-sum(total[:8]))<=1e-9
    return dict(full=total,beats=beats,counts=counts,bounds=bounds,raw_switch=directions,length=L)
def contrasts(old,arms,cold):
    result={};tables={}
    for field,rows in old['groups'].items():
        g=result[field]={}
        for key,w in rows.items():
            if not w['valid']:continue
            ns=w['names'];co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            def contrast(arr):
                if cold:return [math.fsum(x*y for x,y in zip(co,col)) for col in zip(*arr,strict=True)]
                a=np.array(arr);return (a[1]-a[0] if len(a)==2 else (a[3]-a[2])-(a[1]-a[0])).tolist()
            parts=contrast([arms[n]['full'] for n in ns])
            beats=[contrast(slot) for slot in zip(*(arms[n]['beats'] for n in ns),strict=True)]
            assert len(beats)==len(w['beats']) and all(abs(sum(a)-b[6])<=1e-9 for a,b in zip(beats,w['beats']))
            assert abs(sum(parts)-w['full'][6])<=1e-9 and abs(sum(parts[:8])-w['full'][10])<=1e-9
            q=w['Q'][-1];s=sg(w['truth'])
            rec=g[key]=dict(full=parts,beats=beats,names=ns,complete=w['complete'],Q=q,truth=w['truth'],
                  raw_switch=contrast([arms[n]['raw_switch'] for n in ns]))
            if not w['complete']:continue
            bounds=[]
            for j in range(2):
                if cold:
                    lo=hi=q
                    for n,c in zip(ns,co):
                        l,r=arms[n]['bounds'][j]
                        lo+=min(c*l,c*r);hi+=max(c*l,c*r)
                else:
                    b=np.array([arms[n]['bounds'][j] for n in ns])*np.array(co)[:,None]
                    lo=q+float(np.min(b,axis=1).sum());hi=q+float(np.max(b,axis=1).sum())
                bounds.append([lo,hi,sg(hi if s>0 else lo)*s>0])
            cost=parts+[sum(parts[:3]),sum(parts)]
            tests={name:sg(q-v)*s>0 for name,v in zip(FACT+['pose','all'],cost)}
            assert w['right'][-1]==(sg(q)*s>0)
            dominant=sg(parts[5])*sg(sum(parts))>0 and abs(parts[5])>math.fsum(abs(y) for i,y in enumerate(parts) if i!=5)
            rec.update(right=w['right'][-1],bounds=bounds,tests=tests,dominant=dominant)
        proper={k:v for k,v in g.items() if v['complete']}
        correct={k for k,v in proper.items() if v['right']}
        table=tables[field]=dict(total=len(rows),n=len(proper),O=len(correct),missing=sorted(set(rows)-set(g)),
                                  short=sorted(set(g)-set(proper)),effects={})
        for name in FACT+['pose','all']:
            fixed={k for k,v in proper.items() if v['tests'][name]}
            table['effects'][name]=dict(correct=len(fixed),fixed=sorted(fixed-correct),lost=sorted(correct-fixed))
        table['impossible']=[sorted(k for k,v in proper.items() if not v['bounds'][j][2]) for j in range(2)]
        table['mean_abs']=[float(np.mean(abs(np.array([v['full'] for v in proper.values()]))[:,i])) for i in range(9)]
    return result,tables
def score(out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=load(out/'REGISTRATION.json')['source'];old=load(PRE/(role+'.json'))
    prior=old['summary'];old=old['data'];deck=cards(src)
    _,fc,people,raw=frozen(tag)
    names=sorted(fc);jobs=[(n,*src['tasks'][n],deck[n]) for n in names]
    rays=np.load(out/(tag+'_RAYS.npy'),mmap_mode='r')
    tab={k:v for rows in parallel(out,role,cold,jobs,True) for k,v in rows.items()}
    buf=np.empty((len(rays),len(COL)));arms={}
    def assemble(n):
        A,y=tab[n];P=scene(n,cold,fc,people,raw)[:len(A)]
        s=fc[n]['start'];p=rays[s:s+len(A)]
        return A,P,p,y
    def worker(n):
        A,P,p,y=assemble(n)
        a=scan_cold(A);v=fixed_cold(A,P,a,p)
        return a,v
    def end(n,a,v):
        A,P,p,y=assemble(n)
        s=fc[n]['start'];sl=slice(s,s+fc[n]['length'])
        x=make(A,P,a,p,y,v,raw[sl],cold)
        buf[sl]=x;ref=old['arms'][n]
        assert ref['observed']['length']==len(A)
        return reduce_arm(x,len(A),ref,cold)
    cores=queue.SimpleQueue()
    for i in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(i)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for j in range(0,len(names),14):
            resource(out);batch=names[j:j+14]
            if cold:
                values=list(pool.map(worker,batch))
            else:
                pack=list(pool.map(assemble,batch));A,P,p=[np.concatenate(x) for x in list(zip(*pack))[:3]]
                a=scan_main(A);v=fixed_main(A,P,a,p)
                cut=np.cumsum([len(x[0]) for x in pack])[:-1];values=list(zip(np.split(a,cut),np.split(v,cut)))
            arms.update(zip(batch,pool.map(end,batch,*zip(*values)),strict=True))
    groups,tables=contrasts(old,arms,cold)
    for f,table in tables.items():
        z=prior['tables'][f]
        assert table['O']==z['correct'][-1] and table['n']==z['n'] and table['missing']==z['missing'] and table['short']==z['short']
    watch={};gates={}
    for key in ['keep','repair']:
        records={}
        for k,ok in prior[key].items():
            name,id0=k.split('/');v=groups[name][id0];assert ok==v['right']
            records[k]=v
        assert len(records)==7
        watch[key]=dict(O=sum(r['right'] for r in records.values()),dominant=sum(r['dominant'] for r in records.values()),
                        effects={k:sum(v['tests'][k] for v in records.values()) for k in FACT+['pose','all']},
                        impossible=[sorted(k for k,v in records.items() if not v['bounds'][i][2]) for i in range(2)],keys=sorted(records))
    gates['beam_dominant']=all(v['dominant']==7 for v in watch.values())
    gates['beam_sufficient']=all(v['effects']['beam']==7 for v in watch.values()) and all(not v['effects']['beam']['lost'] for v in tables.values())
    totals=[]
    for j in range(len(CAT)):
        a=[arm['counts'][j] for arm in arms.values()]
        totals.append([sum(v[0] for v in a),math.fsum(v[1] for v in a),math.fsum(v[2] for v in a)])
    assert sum(v[0] for v in totals[:4])==prior['active_steps']
    signs={k:groups['registered'][k]['right'] for k in old['cases']};assert len(signs)==13
    summary=dict(tables=tables,watch=watch,gates=gates,counts=dict(zip(CAT,totals)),cases=signs,
                 active=prior['active_steps'],risk=prior['risk'],actor_authorized=False,observational_only=True)
    return dict(data=dict(arms=arms,groups=groups,columns=COL,counts=CAT,parts=FACT),summary=summary,
                arrays=save(out,role+'_PARTS',buf))
