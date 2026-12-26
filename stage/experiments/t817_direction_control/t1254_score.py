"""Post-seal geometry only. Conditional yaw substitution is never a prediction."""
from t1178_control import *
from t1240_response import M,resource
from t1243_geometry import first,hit
from t1243_score import cards,decode as native
from t1254_shape import A,mmap,path,sources,save,five,turn
import numpy as np,math
def probes(g,anchor,xhit,cold):
    m=g.min(2)
    times={anchor,xhit,hit(m,cold)[1],*first(m<50.,cold)}
    if cold:
        times.update(min((val,i+1) for i,val in enumerate(z))[1] for z in m.T)
    else:times.update((m.argmin(0)+1).tolist())
    idx=sorted(j-1 for j in times if j)
    assert 1<=len(idx)<=7 and idx[-1]<len(g)
    return idx
def batch(rows,model,dev):
    cold=dev is None
    q,u,r,w=[np.concatenate(g) for g in zip(*[v[:4] for v in rows])]
    y=turn(q,r,cold);joint=y.copy();joint[:,0]=r[:,0]
    g=five(joint,u,model,dev)
    off=0;items=[];lookup=[]
    for v in rows:
        h=off+len(v[0]);gj=g[off:h]
        indices=probes(gj,v[4],v[5],cold)
        items.append((gj.copy(),indices))
        lookup.extend(off+i for i in indices);off=h
    assert off==len(q)
    # X and Y for the conditional difference; after J restore tilt, lateral,
    # wheel joints and person centers in that fixed order. Only the listed ticks.
    r=r[lookup];p=q[lookup];u=u[lookup];w=w[lookup];y=y[lookup]
    x=p.copy();x[:,0]=r[:,0]
    tilted=joint[lookup].copy();tilted[:,3:7]=r[:,3:7]
    lat=tilted.copy();lat[:,1]=r[:,1]
    assert np.allclose(lat[:,:2],r[:,:2],rtol=0,atol=1.e-12)
    # Vertical translation has no effect on the horizontal footprint.
    obs=np.concatenate([u,u,u,u,u,w]);poses=np.concatenate([x,y,tilted,lat,r,r])
    extra=five(poses,obs,model,dev).reshape(6,len(r),2,5)
    off=0;result=[]
    for gj,indices in items:
        h=off+len(indices);result.append((gj,indices,extra[:,off:h].copy()));off=h
    assert off==len(r)
    return result
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    tag='FORECAST' if cold else 'MAIN_FORECAST';banks=sources(tag)
    pkt=mmap(A/(tag+'_PACKET.npy'));model=load(M);results={}
    for off in range(0,len(jobs),5):
        resource(out);group=[];keys=[]
        for job,idx,start,anchor,xhit,length,recorded in jobs[off:off+5]:
            i,n,N,event,real,w,_,_,_=native(job,cold)
            assert (N,event)==(length,recorded)
            L=len(w);q=path(banks,i,idx,L,cold);u=pkt[start:start+L,:,:2]
            group.append((q,u,real[:-1],w,anchor,xhit));keys.append(n)
        results.update(zip(keys,batch(group,model,None) if cold else group))
    return results
def gpu(rows,out):
    from t1179_main import Device
    dev=Device();model=load(M);keys=sorted(rows)
    for j in range(0,len(keys),18):
        resource(out);names=keys[j:j+18]
        rows.update(zip(names,batch([rows[n] for n in names],model,dev)))
def point(p,j,extra,cold):
    x,y,t,l,w,r=extra
    cells=np.stack([p,x,y,j,t,l,w,r])
    g=cells.min(2)
    if cold:
        gx=g[0]-g[1];gy=g[0]-g[2]
        inter=(g[0]-g[1])-(g[2]-g[3])
        chain=np.stack([g[i]-g[i+1] for i in range(3,7)])
        residual=g[3]-g[7]
    else:
        gx,gy,inter=np.array([[1.,-1.,0.,0.],[1.,0.,-1.,0.],[1.,-1.,-1.,1.]])@g[:4]
        chain=-np.diff(g[3:],axis=0)
        residual=chain.sum(0)
    assert np.max(abs(gx+gy-inter-(g[0]-g[3])))<1.e-9
    assert np.max(abs(chain.sum(0)-g[3]+g[7]))<1.e-9
    return dict(parts_mm=cells.tolist(),minimum=g.tolist(),nearest=cells.argmin(2).tolist(),x=gx.tolist(),yaw=gy.tolist(),
       interaction=inter.tolist(),residual=residual.tolist(),increments=chain.T.tolist(),
       opposed=((gx*gy<0)&(abs(gx)>1.e-10)&(abs(gy)>1.e-10)).tolist())
def arm(v,raw,pred,cold):
    g,indices,extra=raw;assert len(g)==len(pred)==v['L']
    result={key:v[key] for key in ['valid','N','L','actual','full_pred','full_error','anchor','role','start']}
    m=g.min(2);event=hit(m,cold);warn=first(m<50.,cold)
    for key,new in [('events',event),('first50',warn),('safe',not any(warn) and not event[1]),('minima',m.min(0).tolist())]:
        old=v[key];result[key]=[old[0],old[2],new,old[3]]
    assert hit(pred.min(2),cold)==result['events'][0] and first(pred.min(2)<50.,cold)==result['first50'][0]
    assert np.max(abs(pred.min((0,2))-v['minima'][0]))<1.e-9
    result['body_event']=[hit(z[:,:,0],cold) for z in (pred,g)]
    result['points']=pts={str(i+1):point(pred[i],g[i],extra[:,a],cold) for a,i in enumerate(indices)}
    anchor=pts[str(v['anchor'])]
    assert np.max(abs(np.array(anchor['minimum'])[[0,1,7]]-np.array(v['gaps'])[[0,2,3]]))<=1.e-9
    if event[1]:
        person=0 if event[0] in ('front','both') else 1
        result['first_part']=pts[str(event[1])]['nearest'][3][person]
        result['first_switch']=pts[str(event[1])]['nearest'][0][person]!=result['first_part']
    who=v['role'];result['anchor_switch']=anchor['nearest'][0][who]!=anchor['nearest'][3][who]
    result['wheel_decides']=[bool(anchor['minimum'][j][who]<=0.<anchor['parts_mm'][j][who][0]) for j in range(8)]
    return result
def score(src,out,cold,parallel):
    name='INDEPENDENT' if cold else 'MAIN';tag='FORECAST' if cold else 'MAIN_FORECAST'
    verify(load(out/'SEAL.json')['files'])
    index=load(out/(tag+'.json'))['index'];pred=mmap(out/(tag+'_FIVE.npy'))
    old=load(A/(name+'.json'))['data'];ref=old['arms'];book=cards(src)
    jobs=[];records={}
    for n,v in sorted(index.items()):
        t=ref[n];assert t['valid']==v['valid']
        if not t['valid']:records[n]=dict(valid=False);continue
        k,folder=src['tasks'][n];assert v['k']==k
        jobs.append(((v['i'],n,k,folder,book[n],v['T']),v['index'],v['start'],t['anchor'],t['events'][2][1],t['N'],t['actual']))
    assert len(jobs)==610
    rows={n:y for group in parallel(out,name,cold,jobs,True) for n,y in group.items()}
    if not cold:gpu(rows,out)
    buf=np.empty((old['steps'],2,5));offset=budget=0
    for j,((i,n,k,*_),idx,start,*_) in enumerate(jobs):
        if j%40==0:resource(out)
        v=ref[n];raw=rows.pop(n);L=v['L']
        assert offset==v['start']
        records[n]=arm(v,raw,pred[start:start+L],cold)
        buf[offset:offset+L]=raw[0];offset+=L;budget+=len(raw[1])
    assert offset==old['steps'] and budget<=610*7 and not rows
    return dict(arms=records,steps=offset,ticks=old['ticks'],probes=budget,versions=['P','X','J','R'],
        parts=['body','RL','RR','FL','FR'],point_versions=['P','X','Y','J','tilt','lateral','wheels','R'],
        residual_order=['tilt','lateral','wheels','people'],reference=old['reference']),save(out,name+'_JOINT',buf)
def group(pool):
    def one(field):
        def correct(v,j):
            if field=='role':return v['events'][j][0]==v['events'][3][0]
            if field=='exact':return v['events'][j]==v['events'][3]
            if field=='safe':return v['safe'][j]==v['safe'][3]
            return bool(v['first50'][j][field])==bool(v['first50'][3][field])
        s=[{k for k,v in pool.items() if correct(v,j)} for j in range(3)]
        return dict(correct=[len(y) for y in s],fixed=[sorted(s[2]-a) for a in s[:2]],lost=[sorted(a-s[2]) for a in s[:2]],
                    remaining=sorted(set(pool)-s[2]))
    values=[v['points'][str(v['anchor'])] for v in pool.values()]
    sel=[v['role'] for v in pool.values()]
    def average(key):
        return math.fsum(abs(w[key][i]) for w,i in zip(values,sel))/len(values)
    return dict(n=len(pool),role=one('role'),exact=one('exact'),safe=one('safe'),front50=one(0),rear50=one(1),
        permits=[sorted(k for k,v in pool.items() if v['safe'][j] and not v['safe'][3]) for j in range(3)],
        switch_anchor=sum(v['anchor_switch'] for v in pool.values()),switch_first=sum(v.get('first_switch',False) for v in pool.values()),
        joint_hit=sum(bool(v['events'][2][1]) for v in pool.values()),
        wheel_at_anchor=[sum(v['wheel_decides'][j] for v in pool.values()) for j in [0,1,3,7]],
        wheel_at_first=sum(v.get('first_part',0)>0 for v in pool.values()),
        body_disagrees=[sum(v['body_event'][a][0]!=v['events'][b][0] for v in pool.values()) for a,b in [(0,0),(1,2)]],
        opposed=sum(w['opposed'][i] for w,i in zip(values,sel)),
        mean_abs_mm={key:average(key) for key in ('x','yaw','interaction','residual')})
def collect(d):
    a={n:v for n,v in d['arms'].items() if v['valid']}
    errors={n:v for n,v in a.items() if v['full_error']}
    other={n:v for n,v in a.items() if n not in errors}
    lost={n:v for n,v in a.items() if v['events'][0][0]==v['events'][3][0]!=v['events'][1][0]}
    missed={n:v for n,v in errors.items() if v['events'][1][0]!=v['events'][3][0]}
    g={tag:group(pool) for tag,pool in [('all',a),('six',errors),('other',other),('lost',lost),('missed',missed)]}
    z=g['all']
    gates=dict(original_six=g['six']['role']['correct'][2]==6,restore_four=g['lost']['role']['correct'][2]==4,
        restore_one=g['missed']['role']['correct'][2]==1,hold_role=not any(z['role']['lost']),hold_time=not any(z['exact']['lost']),
        hold50=not any(z['front50']['lost']+z['rear50']['lost']),zero_permit=not z['permits'][2])
    ref=d['reference'];protection={}
    for k,v in ref['protected'].items():
        pair=[a[n] for n in v['names']]
        protection[k]=dict(**v,J_safe=[p['safe'][2] for p in pair],J_mm=[p['minima'][2] for p in pair],J_event=[p['events'][2] for p in pair])
    return dict(**g,keys=sorted(errors),X_lost=sorted(lost),X_missed=sorted(missed),gates=gates,hypothesis=all(gates.values()),
        missing=len(d['arms'])-len(a),protected=protection,reference=ref,actor_authorized=False)
def audit(d,s):
    records=d['arms'];allrows=sorted(n for n,v in records.items() if v['valid'])
    assert len(records)==672 and len(allrows)==610 and s['missing']==62
    assert d['steps']==545173 and d['ticks']==907121 and d['probes']<=610*7
    assert s['reference']==d['reference'] and not s['actor_authorized']
    assert len(s['protected'])==4 and sum(v['conflict'] for v in s['protected'].values())==3
    for key,v in s['protected'].items():
        assert v['J_safe']==[records[n]['safe'][2] for n in v['names']]
    assert s['all']['role']['correct'][:2]==[426,591] and s['all']['exact']['correct'][:2]==[426,565]
    assert s['six']['role']['correct'][:2]==[0,5] and s['six']['exact']['correct'][:2]==[0,3]
    six=[n for n in allrows if records[n]['full_pred']!=records[n]['actual']]
    wrong=[{n for n in allrows if records[n]['events'][j][0]!=records[n]['events'][3][0]} for j in [0,1]]
    assert s['keys']==six and s['X_lost']==sorted(wrong[1]-wrong[0]) and s['X_missed']==sorted(wrong[1]&set(six))
    for tag,names,N in [('all',allrows,610),('six',six,6),('other',sorted(set(allrows)-set(six)),604),
                        ('lost',s['X_lost'],4),('missed',s['X_missed'],1)]:
        z=s[tag];assert z['n']==len(names)==N
        v=[records[n] for n in names]
        times=np.array([[j[1] for j in r['events']] for r in v]);ev=np.array([[j[0] for j in r['events']] for r in v])
        w=np.array([r['first50'] for r in v])>0
        safe=~w.any(2)&(times==0)
        for field,y in [('role',ev),('exact',times),('safe',safe),('front50',w[:,:,0]),('rear50',w[:,:,1])]:
            b=y[:,:3]==y[:,3:4]
            if field=='exact':b&=ev[:,:3]==ev[:,3:4]
            assert b.sum(0).tolist()==z[field]['correct']
            for j in (0,1):
                for col,mask in [('fixed',~b[:,j]&b[:,2]),('lost',b[:,j]&~b[:,2])]:
                    assert sorted(names[k] for k in np.flatnonzero(mask))==z[field][col][j]
            assert sorted(names[k] for k in np.flatnonzero(~b[:,2]))==z[field]['remaining']
        assert (safe[:,:3]&~safe[:,3:4]).sum(0).tolist()==list(map(len,z['permits']))
        for field,num in z['mean_abs_mm'].items():
            assert abs(np.mean([abs(r['points'][str(r['anchor'])][field][r['role']]) for r in v])-num)<1.e-9
    assert s['hypothesis']==all(s['gates'].values())
