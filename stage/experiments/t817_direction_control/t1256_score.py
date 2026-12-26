"""T1256 post-seal lateral attribution. Measured states stay inside this scoring stage."""
from t1178_control import *
from t1240_response import M,resource
from t1243_geometry import first,hit
from t1243_score import cards,decode as native
from t1256_shape import A,X,J,mmap,path,sources,save
from t1254_shape import five
from t1255_score import pairs,flags
import numpy as np

def clocks(g,cold):
    if cold:
        m=g.min(2)
        return hit(m,True),first(m<50.,True)
    mask=(g<=0.).any(2);on=mask.any(1)
    pos=int(on.argmax())+1 if on.any() else 0
    side=['none','front','rear','both'][int(mask[pos-1]@[1,2])] if pos else 'none'
    warn=(g<50.).any(2)
    return [side,pos],np.where(warn.any(0),warn.argmax(0)+1,0).tolist()

def batch(group,model,dev):
    cold=dev is None
    q,u,r,w,b=[np.concatenate(z) for z in zip(*[row[:5] for row in group])]
    assert np.max(abs(q[:,1]*1000-b))<1.e-9
    car=q.copy()
    if cold:
        dy=1000.*(r[:,1]-q[:,1])
        car[:,0]=r[:,0];car[:,3:7]=r[:,3:7]
        p=u.copy();p[:,:,1]-=dy[:,None]/1000.
    else:
        dy=r[:,1]*1000.-b
        car[:,:2]=r[:,:2];car[:,3:7]=r[:,3:7]
        p=u
    gap=five(car,p,model,dev)
    assert gap.shape==(len(q),2,5) and np.isfinite(gap).all()
    at=0;chunks=[];indices=[]
    for row in group:
        stop=at+len(row[0])
        g=gap[at:stop]
        e,f=clocks(g,cold)
        ticks=sorted({*row[5],e[1],*f}-{0})
        assert len(ticks)<=9 and all(1<=j<=len(g) for j in ticks)
        indices.extend(at+j-1 for j in ticks)
        chunks.append((g.copy(),dy[at:stop].copy(),ticks));at=stop
    assert at==len(q)
    result=[];s=0
    if indices:
        q0=r[indices];obs=np.concatenate((u[indices],w[indices]))
        checks=five(np.concatenate((q0,q0)),obs,model,dev).reshape(2,len(indices),2,5)
    for g,shift,ticks in chunks:
        extra={j:checks[:,s+i].copy() for i,j in enumerate(ticks)}
        result.append((g,shift,extra));s+=len(ticks)
    assert s==len(indices)
    return result

def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    tag='FORECAST' if cold else 'MAIN_FORECAST';banks=sources(tag)
    pkt=mmap(A/(tag+'_PACKET.npy'));vec=mmap(out/(tag+'_Y_MM.npy'))
    model=load(M);results={}
    for off in range(0,len(jobs),5):
        resource(out);group=[];keys=[]
        for job,idx,start,length,recorded,shared in jobs[off:off+5]:
            i,n,N,event,real,w,_,_,_=native(job,cold)
            assert (N,event)==(length,recorded)
            L=len(w);q=path(banks,i,idx,L,cold);u=pkt[start:start+L,:,:2]
            group.append((q,u,real[:-1],w,vec[start:start+L,0],shared));keys.append(n)
        results.update(zip(keys,batch(group,model,None) if cold else group))
    return results

def gpu(rows,out):
    from t1179_main import Device
    dev=Device();model=load(M);names=sorted(rows)
    for j in range(0,len(names),16):
        resource(out);part=names[j:j+16]
        rows.update(zip(part,batch([rows[n] for n in part],model,dev)))

def point(j,prev,g,dy,extra,cold):
    idx=j-1;group=np.stack((prev[idx],g[idx],*extra))
    m=group.min(2)
    if cold:
        diff=np.stack([m[k]-m[k-1] for k in range(1,4)])
        early=float(dy[min(100,idx)])
        late=float(dy[idx]-early)
    else:
        diff=np.diff(m,axis=0)
        late=float(dy[idx]-dy[100]) if idx>100 else 0.
        early=float(dy[idx]-late)
    assert abs(diff.sum(0)+m[0]-m[3]).max()<1.e-9
    return dict(shift_mm=float(dy[idx]),first_mm=early,later_mm=late,
         parts=group.tolist(),minima=m.tolist(),change=diff.tolist(),nearest=group.argmin(2).tolist())

def discrep(r,field,i):
    # First disputed clock only, with one row per disputed person. R is not a forecast.
    contact=field=='contact';k=None if contact else int(field=='rear50')
    def key(h):
        return r['events'][h] if contact else [field,r['first50'][h][k]]
    left=key(i);right=key(3)
    if left==right:return []
    j=min(v for v in (left[1],right[1]) if v)
    sides=[k] if not contact else [c for c,s in enumerate(['front','rear']) if
         (left[1]==j and left[0] in (s,'both'))!=(right[1]==j and right[0] in (s,'both'))]
    assert sides
    z=r['points'][str(j)];out=[]
    for c in sides:
        boundary=0. if contact else 50.
        mm=[a[c] for a in z['minima']]
        labels=[v<=0. if contact else v<50. for v in mm]
        assert labels[i-1]!=labels[-1],(left,right,c,mm)
        need=abs(mm[0]-boundary)
        out.append(dict(step=j,person=c,values=mm,active=labels,lower_bound_T_mm=need,
            shift_mm=z['shift_mm'],first_mm=z['first_mm'],later_mm=z['later_mm'],
            parts=[v[c] for v in z['nearest']],change=[v[c] for v in z['change']]))
    return out

def arm(t,old,raw,prev,cold):
    g,dy,extra=raw;L=t['L'];assert len(prev)==len(g)==len(dy)==L
    r={k:t[k] for k in ['valid','N','L','actual','full_pred','full_error','anchor','role','start','k','command','x_event']}
    p=prev.min(2);m=g.min(2)
    assert clocks(prev,cold)==(t['events'][2],t['first50'][2])
    e,w=clocks(g,cold)
    for field,new in [('events',e),('first50',w),('safe',not any(w) and not e[1]),('minima',m.min(0).tolist())]:
        a=t[field];r[field]=[a[0],a[2],new,a[3]]
    r['first_parts']=[int(h.argmin()) if h.min()<=0 else None for h in g[e[1]-1]] if e[1] else [None,None]
    r['probe_max_mm']=max(float(np.max(abs(g[int(j)-1]-np.asarray(pt['parts_mm'][5])))) for j,pt in old['points'].items())
    lim=abs(g-prev)-abs(dy)[:,None,None]
    r['bound_excess_mm']=max(0.,float(lim.max()))
    assert max(r['bound_excess_mm'],r['probe_max_mm'])<=1.e-9
    r['min_change_mm']=(m.min(0)-p.min(0)).tolist()
    r['y_mm']=[float(dy[min(100,L-1)]),float(dy[-1]),float(abs(dy).max())]
    r['points']={str(j):point(j,prev,g,dy,y,cold) for j,y in extra.items()}
    r['dispute']={tag:{field:discrep(r,field,i) for field in ['contact','front50','rear50']} for i,tag in [(1,'T'),(2,'V')]}
    return r

def score(src,out,cold,parallel):
    name='INDEPENDENT' if cold else 'MAIN';tag='FORECAST' if cold else 'MAIN_FORECAST'
    verify(load(out/'SEAL.json')['files'])
    index=load(out/(tag+'.json'))['index']
    old=load(X/(name+'.json'))['data'];ref=old['arms'];book=cards(src)
    origin=load(J/(name+'.json'))['data']['arms']
    prev=mmap(X/(name+'_TILT.npy'));jobs=[];records={}
    for n,v in sorted(index.items()):
        t=ref[n];assert t['valid']==v['valid']
        if not t['valid']:records[n]=dict(valid=False);continue
        k,folder=src['tasks'][n];assert v['k']==k
        shared=[j for i in [2,3] for j in [t['events'][i][1],*t['first50'][i]]]
        jobs.append(((v['i'],n,k,folder,book[n],v['T']),v['index'],v['start'],t['N'],t['actual'],shared))
    assert len(jobs)==610
    rows={n:y for group in parallel(out,name,cold,jobs,True) for n,y in group.items()}
    if not cold:gpu(rows,out)
    buf=np.empty((old['steps'],2,5));offset=total=checks=0
    for j,((i,n,k,*_),idx,start,*_) in enumerate(jobs):
        if j%40==0:resource(out)
        t=ref[n];raw=rows.pop(n);L=t['L']
        assert offset==t['start']
        records[n]=arm(t,origin[n],raw,prev[offset:offset+L],cold)
        buf[offset:offset+L]=raw[0];offset+=L;total+=len(origin[n]['points']);checks+=len(raw[2])
    assert offset==old['steps']==545173 and total==old['probes']==2036 and not rows and checks<=610*9
    earlier=load(R/'t1252_scan_clock'/(name+'.json'))['data']
    pr=pairs(records,earlier['registered'],cold)
    for key,p in pr.items():
        for field in ('safe','event','mm'):p['V_'+field]=p.pop('T_'+field)
    d=dict(arms=records,steps=offset,ticks=old['ticks'],probes=total,checked_ticks=checks,versions=['P','T','V','R'],
        parts=['body','RL','RR','FL','FR'],chain=['T','V','W','R'],reference=old['reference'],pairs=pr)
    return d,save(out,name+'_LATERAL',buf),collect(d,cold)

def collect(d,cold):
    a={n:r for n,r in d['arms'].items() if r['valid']};names=set(a)
    b=flags(a,cold);b['Trear_to_Vfront']=b.pop('Jrear_to_Tfront')
    prev=load(X/'RESULT.json')['summary']
    groups=dict(all=names,six={n for n,r in a.items() if r['full_error']},
        four={n for n,r in a.items() if r['events'][0][0]==r['events'][3][0]!=r['x_event'][0]},
        old_role=b['role'][1],old_exact=b['exact'][1],old_errors=names-b['exact'][1],
        front_lost=set(prev['all']['front_clock']['lost'][1]),rear_lost=set(prev['all']['rear_clock']['lost'][1]),
        other=names-{n for n,r in a.items() if r['full_error']})
    def group(pool,full):
        z=dict(n=len(pool))
        for f in ('role','exact','front50','rear50','safe','front_clock','rear_clock'):
            sets=[p&pool for p in b[f]]
            item=z[f]=dict(correct=[len(q) for q in sets])
            if full or f in ('role','exact'):
                item.update(lost=[sorted(h-sets[2]) for h in sets[:2]],fixed=[sorted(sets[2]-h) for h in sets[:2]],
                            remaining=sorted(pool-sets[2]))
        for f in ('early','late','permit','rear_to_front','Trear_to_Vfront'):
            z[f]=[sorted(h&pool) for h in b[f]]
        return z
    out={k:group(pool,k=='all') for k,pool in groups.items()}
    out['keys']={k:sorted(p) for k,p in groups.items() if k not in ('all','old_role','old_exact','other')}
    z=out['all']
    contact=dict(repair_both=groups['old_errors']<=b['exact'][2],hold609=b['role'][1]<=b['role'][2],
        hold608=b['exact'][1]<=b['exact'][2],all_exact=names==b['role'][2]==b['exact'][2])
    clearance=dict(hold_state=all(b[f][1]<=b[f][2] for f in ('front50','rear50','safe')),
        no_permit=not z['permit'][2],no_conversion=not z['rear_to_front'][2] and not z['Trear_to_Vfront'][2])
    for side in ('front','rear'):
        f=b[side+'_clock']
        clearance[side+'_keep']=f[1]<=f[2];clearance[side+'_repair_three']=groups[side+'_lost']<=f[2]
        clearance[side+'_all']=f[2]==names
    risk={}
    for typ in ('loss','gain'):
        sample=[p for p in d['pairs'].values() if p['kind']==typ]
        risk[typ]=dict(n=len(sample),correct=[sum(p['s'][j]==p['truth'] for p in sample) for j in range(4)],
                    conflicts=sum(p['conflict'] for p in sample),support=sum(p['supported'] for p in sample))
    gates=dict(contact=all(contact.values()),clearance=all(clearance.values()),
               protect=all(p['s'][2]==p['truth'] for p in d['pairs'].values()))
    split={}
    for lab,i in [('T',1),('V',2)]:
        split[lab]={}
        for field,f in [('contact','exact'),('front50','front_clock'),('rear50','rear_clock')]:
            vals={k:r['dispute'][lab][field] for k,r in a.items() if r['dispute'][lab][field]}
            assert set(vals)==names-b[f][i]
            items=[item for row in vals.values() for item in row]
            def count(j):return sum(t['active'][j]==t['active'][3] for t in items)
            split[lab][field]=dict(arms=len(vals),points=len(items),matched=[count(j) for j in range(4)],
                 first_larger=sum(abs(x['first_mm'])>abs(x['later_mm']) for x in items),
                 under_lower_bound=sum(abs(x['shift_mm'])+1.e-9<x['lower_bound_T_mm'] for x in items))
    return dict(**out,contact=contact,clearance=clearance,gates=gates,hypothesis=all(gates.values()),
            missing=len(d['arms'])-len(a),risk=risk,disputes=split,checked_ticks=d['checked_ticks'],
            R_both=sum(r['safe'][3] for r in a.values()),
            probe_max_mm=max(r['probe_max_mm'] for r in a.values()),
            excess=max(r['bound_excess_mm'] for r in a.values()),reference=d['reference'],actor_authorized=False)

def audit(d,s):
    a={n:r for n,r in d['arms'].items() if r['valid']};z=s['all'];keys=s['keys']
    prev=load(X/'RESULT.json')['summary']
    assert len(d['arms'])==672 and len(a)==610 and s['missing']==62
    assert d['steps']==545173 and d['ticks']==907121 and d['probes']==2036
    assert s['probe_max_mm']<=1.e-9 and s['excess']<=1.e-9
    assert keys['six']==prev['keys']['six'] and keys['four']==prev['keys']['lost']
    assert keys['old_errors']==prev['all']['exact']['remaining'] and len(keys['old_errors'])==2
    assert z['role']['correct'][:2]==[426,609] and z['exact']['correct'][:2]==[426,608]
    assert z['front_clock']['correct'][1]==605 and z['rear_clock']['correct'][1]==598
    assert len(keys['front_lost'])==len(keys['rear_lost'])==3 and s['R_both']==71
    assert s['risk']['loss']['n']==4 and s['risk']['gain']['n']==9 and s['risk']['loss']['conflicts']==3
    assert s['reference']==d['reference'] and not s['actor_authorized']
    assert s['reference']['support']==2 and s['reference']['interaction']==[52,58]
    assert s['reference']['primary']==[159,170] and s['reference']['registered']==[397,404]
    for field in ('role','exact','safe','front50','rear50','front_clock','rear_clock'):
        h=z[field]
        for i in range(2):
            assert h['correct'][2]==h['correct'][i]+len(h['fixed'][i])-len(h['lost'][i])
        assert h['correct'][1]==prev['all'][field]['correct'][2]
        assert len(h['remaining'])==610-h['correct'][2]
        assert set(h['remaining'])==(set(prev['all'][field]['remaining'])-set(h['fixed'][1]))|set(h['lost'][1])
    assert sum(len(r['points']) for r in a.values())==s['checked_ticks']<=610*9
    assert s['hypothesis']==all(s['gates'].values())
