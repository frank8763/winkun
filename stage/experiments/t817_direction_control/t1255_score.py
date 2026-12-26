"""T1255. Post-seal counterfactual prefix, no policy or optimizer."""
from t1178_control import *
from t1240_response import M,resource
from t1243_geometry import first,hit,orient
from t1243_score import cards,decode as native
from t1255_shape import A,X,mmap,path,sources,save,vertical,matrix,angle
from t1254_shape import five
import numpy as np, math

def batch(group,model,dev):
    q,u,r,b=[np.concatenate(z) for z in zip(*group)]
    car=q.copy();car[:,0]=r[:,0]
    if dev is None:
        from t1179_cold import ang
        psi=np.array([ang(h) for h in r])
        stripped=r.copy();stripped[:,3:7]=orient(r,-psi,True)
        car[:,3:7]=orient(stripped,psi,True)
        assert np.max(abs(car[:,3:7]-r[:,3:7]))<=1.e-12
        tilt=angle(b,vertical(r),True)
    else:
        car[:,3:7]=r[:,3:7]
        tilt=angle(b,matrix(r,True),False)
    gap=five(car,u,model,dev)
    assert gap.shape==(len(q),2,5) and np.isfinite(gap).all() and np.isfinite(tilt).all()
    offset=0;result=[]
    for row in group:
        stop=offset+len(row[0])
        result.append((gap[offset:stop].copy(),tilt[offset:stop].copy()))
        offset=stop
    assert offset==len(gap)
    return result

def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    tag='FORECAST' if cold else 'MAIN_FORECAST';banks=sources(tag)
    pkt=mmap(A/(tag+'_PACKET.npy'));vec=mmap(out/(tag+'_VERTICAL.npy'))
    model=load(M);results={}
    for off in range(0,len(jobs),5):
        resource(out);group=[];keys=[]
        for job,idx,start,length,recorded in jobs[off:off+5]:
            i,n,N,event,real,w,_,_,_=native(job,cold)
            assert (N,event)==(length,recorded)
            L=len(w);q=path(banks,i,idx,L,cold);u=pkt[start:start+L,:,:2]
            group.append((q,u,real[:-1],vec[start:start+L]));keys.append(n)
        results.update(zip(keys,batch(group,model,None) if cold else group))
    return results

def gpu(rows,out):
    from t1179_main import Device
    dev=Device();model=load(M);names=sorted(rows)
    for j in range(0,len(names),16):
        resource(out);part=names[j:j+16]
        rows.update(zip(part,batch([rows[n] for n in part],model,dev)))

def arm(t,v,raw,joint,cold):
    g,tilt=raw;L=t['L'];assert len(g)==len(joint)==len(tilt)==L
    r={k:t[k] for k in ['valid','N','L','actual','full_pred','full_error','anchor','role','start']}
    r.update(k=v['k'],command=v['command'],x_event=t['events'][1])
    jg=joint.min(2);m=g.min(2)
    assert hit(jg,cold)==t['events'][2] and first(jg<50.,cold)==t['first50'][2]
    if cold:
        e=hit(m,True);w=first(m<50.,True);mins=[float(min(h)) for h in m.T]
    else:
        mask=(g<=0.).any(2);on=np.any(mask,1)
        pos=int(on.argmax())+1 if on.any() else 0
        e=[['none','front','rear','both'][int(mask[pos-1]@[1,2])] if pos else 'none',pos]
        warn=(g<50.).any(2);w=np.where(warn.any(0),warn.argmax(0)+1,0).tolist();mins=g.min((0,2)).tolist()
    for field,new in [('events',e),('first50',w),('safe',not any(w) and not e[1]),('minima',mins)]:
        old=t[field];r[field]=[old[0],old[2],new,old[3]]
    r['first_parts']=[int(h.argmin()) if h.min()<=0 else None for h in g[e[1]-1]] if e[1] else [None,None]
    r['prefix_margin_mm']=float(np.min(abs(m[:e[1] or L])))
    r['min_change_mm']=(np.asarray(mins)-np.asarray(t['minima'][2])).tolist()
    r['probe_max_mm']=max(float(np.max(abs(g[int(j)-1]-np.asarray(pt['parts_mm'][4])))) for j,pt in t['points'].items())
    assert r['probe_max_mm']<=1.e-9
    p=t['points'][str(t['anchor'])];who=t['role']
    r['anchor_chain_mm']=[z[who] for z in p['minimum'][3:]]
    r['point_matches']=bool((m[t['anchor']-1,who]<=0)==(p['minimum'][7][who]<=0))
    r['tilt_peak_mrad']=float(tilt.max())
    r['tilt_mean_mrad']=float(tilt.mean())
    step=dict(anchor=t['anchor'],beat_end=min(101,L),before_command=v['command']+1 if 0<v['command']<L else 0)
    step.update({lab:ev[1] for lab,ev in zip(['P','J','T','R'],r['events'])})
    def log(j):
        if not j:return None
        return dict(step=j,pose=j-1,mrad=float(tilt[j-1]),J_mm=jg[j-1].tolist(),T_mm=m[j-1].tolist(),
            delta_mm=(m[j-1]-jg[j-1]).tolist())
    r['landmarks']={lab:log(j) for lab,j in step.items()}
    r['truncated_beat']=L<101
    return r

def pairs(records,previous,cold):
    z={}
    for key,v in previous.items():
        if not (v['valid'] and v['actual']['s'] and v['kind'] in ('loss','gain')):continue
        a,b=[records[n] for n in v['names']]
        if cold:
            s=[(int(b['safe'][i])-int(a['safe'][i])) or
               (int(a['events'][i][1]>0)-int(b['events'][i][1]>0)) for i in range(4)]
        else:
            ranks=np.array([[2 if ok else int(e[0]=='none') for e,ok in zip(r['events'],r['safe'])] for r in (a,b)])
            s=np.sign(ranks[1]-ranks[0]).tolist()
        z[key]=dict(kind=v['kind'],names=v['names'],truth=v['actual']['s'],s=s,
             G=v['truth'],proxy=v['G'][1],supported=v['supported'],conflict=v['actual']['conflict'],prox=v['actual']['prox'],
             T_mm=[r['minima'][2] for r in (a,b)],T_event=[r['events'][2] for r in (a,b)],T_safe=[r['safe'][2] for r in (a,b)])
    return z

def score(src,out,cold,parallel):
    name='INDEPENDENT' if cold else 'MAIN';tag='FORECAST' if cold else 'MAIN_FORECAST'
    verify(load(out/'SEAL.json')['files'])
    index=load(out/(tag+'.json'))['index']
    old=load(X/(name+'.json'))['data'];ref=old['arms'];book=cards(src)
    joint=mmap(X/(name+'_JOINT.npy'));jobs=[];records={}
    for n,v in sorted(index.items()):
        t=ref[n];assert t['valid']==v['valid']
        if not t['valid']:records[n]=dict(valid=False);continue
        k,folder=src['tasks'][n];assert v['k']==k
        jobs.append(((v['i'],n,k,folder,book[n],v['T']),v['index'],v['start'],t['N'],t['actual']))
    assert len(jobs)==610
    rows={n:y for group in parallel(out,name,cold,jobs,True) for n,y in group.items()}
    if not cold:gpu(rows,out)
    buf=np.empty((old['steps'],2,5));offset=total=0
    for j,((i,n,k,*_),idx,start,*_) in enumerate(jobs):
        if j%40==0:resource(out)
        t=ref[n];raw=rows.pop(n);L=t['L']
        assert offset==t['start']
        records[n]=arm(t,index[n],raw,joint[offset:offset+L],cold)
        buf[offset:offset+L]=raw[0];offset+=L;total+=len(t['points'])
    assert offset==old['steps']==545173 and total==old['probes']==2036 and not rows
    earlier=load(R/'t1252_scan_clock'/(name+'.json'))['data']
    pr=pairs(records,earlier['registered'],cold)
    d=dict(arms=records,steps=offset,ticks=old['ticks'],probes=total,versions=['P','J','T','R'],
        parts=['body','RL','RR','FL','FR'],chain=['J','T','lateral','wheels','R'],reference=old['reference'],pairs=pr)
    return d,save(out,name+'_TILT',buf),collect(d,cold)

def flags(a,cold):
    ns=sorted(a);rows=[a[n] for n in ns]
    fields=['role','exact','front50','rear50','safe','front_clock','rear_clock','early','late','permit','rear_to_front','Jrear_to_Tfront']
    if cold:
        def test(r,j):
            e,t=r['events'][j];real,at=r['events'][3]
            f,b=r['first50'][j];p,q=r['first50'][3]
            ok=r['safe'][j]
            assert ok==(not any((t,f,b)))
            return [e==real,(e,t)==(real,at),bool(f)==bool(p),bool(b)==bool(q),ok==r['safe'][3],f==p,b==q,
                e==real and 0<t<at,e==real and t>at>0,ok and not r['safe'][3],
                real=='rear' and e=='front',r['events'][1][0]=='rear' and e=='front']
        masks={n:[test(r,j) for j in range(3)] for n,r in a.items()}
        return {f:[{n for n in ns if masks[n][j][i]} for j in range(3)] for i,f in enumerate(fields)}
    e=np.asarray([[x[0] for x in r['events']] for r in rows])
    t=np.array([[x[1] for x in r['events']] for r in rows])
    w=np.array([r['first50'] for r in rows]);safe=(t==0)&~(w>0).any(2)
    assert np.array_equal(safe,np.array([r['safe'] for r in rows]))
    def eq(z):return z[:,:3]==z[:,3:4]
    role=eq(e);f,b=w.transpose(2,0,1)
    tests=[role,role&eq(t),eq(f>0),eq(b>0),eq(safe),eq(f),eq(b),
        role&(t[:,:3]>0)&(t[:,:3]<t[:,3:4]),role&(t[:,3:4]>0)&(t[:,:3]>t[:,3:4]),
        safe[:,:3]&~safe[:,3:4],(e[:,3:4]=='rear')&(e[:,:3]=='front'),(e[:,1:2]=='rear')&(e[:,:3]=='front')]
    return {field:[{ns[i] for i in np.flatnonzero(mask)} for mask in m.T] for field,m in zip(fields,tests)}

def collect(d,cold):
    a={n:r for n,r in d['arms'].items() if r['valid']};names=set(a)
    b=flags(a,cold);wrong=names-b['role'][1]
    xbad={n for n,r in a.items() if r['x_event'][0]!=r['events'][3][0]}
    six={n for n,r in a.items() if r['full_error']}
    points={n for n in wrong if a[n]['point_matches']}
    groups=dict(all=names,six=six,lost=xbad&b['role'][0],missed=xbad&six,eleven=wrong,ten=points,
                other=names-six,single=wrong-points,old_role=b['role'][1],old_exact=b['exact'][1])
    def group(pool,full):
        z=dict(n=len(pool))
        for f in ('role','exact','front50','rear50','safe','front_clock','rear_clock'):
            sets=[p&pool for p in b[f]]
            item=z[f]=dict(correct=[len(q) for q in sets])
            if full or f in ('role','exact'):
                item.update(lost=[sorted(h-sets[2]) for h in sets[:2]],fixed=[sorted(sets[2]-h) for h in sets[:2]],
                            remaining=sorted(pool-sets[2]))
        for f in ('early','late','permit','rear_to_front','Jrear_to_Tfront'):
            z[f]=[sorted(h&pool) for h in b[f]]
        return z
    out={key:group(pool,key=='all') for key,pool in groups.items()}
    out['keys']={k:sorted(p) for k,p in groups.items() if k not in ('all','old_role','old_exact','other')}
    z=out['all']
    gates=dict(recover_ten=points<=b['role'][2],keep_599=b['role'][1]<=b['role'][2],keep_591=b['exact'][1]<=b['exact'][2],
          increase_exact=len(b['exact'][2])>len(b['exact'][1]),six=six<=b['role'][2],four=groups['lost']<=b['role'][2],
          hold50=all(b[f][1]<=b[f][2] for f in ('front50','rear50','safe')),no_permit=not z['permit'][2],
          no_conversion=not z['rear_to_front'][2] and not z['Jrear_to_Tfront'][2])
    risk={}
    for typ in ('loss','gain'):
        pairs=[p for p in d['pairs'].values() if p['kind']==typ]
        risk[typ]=dict(n=len(pairs),correct=[sum(p['s'][j]==p['truth'] for p in pairs) for j in range(4)],
                    conflicts=sum(p['conflict'] for p in pairs),support=sum(p['supported'] for p in pairs))
    margins=sorted((r['prefix_margin_mm'],n) for n,r in a.items())
    return dict(**out,gates=gates,hypothesis=all(gates.values()),all_exact=len(b['exact'][2])==len(a),
            missing=len(d['arms'])-len(a),risk=risk,minimum=[*margins[0]],median_mm=float(np.median([t for t,n in margins])),
            probe_max_mm=max(r['probe_max_mm'] for r in a.values()),reference=d['reference'],actor_authorized=False)

def audit(d,s):
    a={n:r for n,r in d['arms'].items() if r['valid']};z=s['all'];keys=s['keys']
    prev=load(X/'RECOVERED_AUDIT.json')['summary']
    assert len(d['arms'])==672 and len(a)==610 and s['missing']==62
    assert d['steps']==545173 and d['ticks']==907121 and d['probes']==2036 and s['probe_max_mm']<=1.e-9
    for k in ['six','lost','missed']:assert keys[k]==prev['keys'][k]
    assert keys['eleven']==prev['all']['role']['remaining'] and len(keys['ten'])==10 and len(keys['single'])==1
    assert sorted(n for n,v in a.items() if v['events'][1]!=v['events'][3])==prev['all']['exact']['remaining']
    assert z['role']['correct'][:2]==[426,599] and z['exact']['correct'][:2]==[426,591]
    assert s['risk']['loss']['n']==4 and s['risk']['gain']['n']==9 and s['risk']['loss']['conflicts']==3
    assert s['reference']==d['reference'] and not s['actor_authorized']
    assert s['reference']['support']==2 and s['reference']['interaction']==[52,58]
    assert s['reference']['primary']==[159,170] and s['reference']['registered']==[397,404]
    for field in ('role','exact','safe','front50','rear50','front_clock','rear_clock'):
        h=z[field]
        for i in range(2):
            assert h['correct'][2]==h['correct'][i]+len(h['fixed'][i])-len(h['lost'][i])
        assert len(h['remaining'])==610-h['correct'][2]
    assert s['hypothesis']==all(s['gates'].values())
