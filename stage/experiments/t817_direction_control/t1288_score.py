"""Read native decisions and TRAIN motion witnesses strictly after both forecasts."""
from t1288_rays import *
from t1243_score import cards
def decode(jobs,cold,out):
    assert (out/'SEAL.json').exists()
    table={}
    for i,(n,k,folder,card) in enumerate(jobs):
        if not i%8:resource(out)
        with (ROOT/folder/'decisions.jsonl').open('rb') as file:
            if cold: records=[json.loads(line) for line in itertools.islice(file,k,None)]
            else:records=list(map(json.loads,list(file)[k:]))
        assert all(w['k']==k+j and w['frame']['step']==100*(k+j) for j,w in enumerate(records))
        assert 1<=len(records)<=18-k
        sensor=[r['frame']['inner'][-1] for r in records]
        assert all(v['step']==100*(j+k) for j,v in enumerate(sensor))
        if len(sensor)==1:
            table[n]=np.empty((0,103));continue
        pos=np.array([x['pose'] for x in sensor]);m=len(sensor)-1
        origin=np.array(card['origin'][:2]);vel=np.array(card['velocity'][:2])
        if cold:
            z=complex(*pos[0,:2]);ax=np.exp(-1j*pos[0,2]);w=(pos[1:,0]+1j*pos[1:,1]-z)*ax
            points=[]
            for a,b in zip(origin,vel):
                c=(complex(*a)+np.arange(k+1,k+1+m)*.2*complex(*b)-z)*ax
                points.extend((c.real,c.imag))
            scene=np.column_stack([w.real,w.imag,pos[1:,2]-pos[0,2],*points])
        else:
            c,s=math.cos(pos[0,2]),math.sin(pos[0,2]);rot=np.array([[c,-s],[s,c]])
            people=origin[None]+np.arange(k+1,k+1+m)[:,None,None]/5*vel[None]
            scene=np.column_stack([(pos[1:,:2]-pos[0,:2])@rot,pos[1:,2]-pos[0,2],((people-pos[0,:2])@rot).reshape(m,4)])
        d=np.asarray([x['ray_m'] for x in sensor[1:]]);who=np.asarray([x['role_ids'] for x in sensor[1:]])
        assert np.max(abs(d/6-np.array([r['frame']['packet'][:48] for r in records[1:]])))<=3.e-7
        table[n]=np.column_stack((scene,d,who))
    return table
def score(out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=load(out/'REGISTRATION.json')['source'];info=load(out/(tag+'.json'))['data']
    meta=info['arms'];names=sorted(meta);labels=cards(src)
    jobs=[(n,*src['tasks'][n],labels[n]) for n in names]
    tab={k:v for d in parallel(out,role,cold,jobs,True) for k,v in d.items()}
    old=load(V/(role+'.json'));data=old['data'];s=old['summary']
    assert len(tab)==610 and set(tab)==set(data['arms'])
    raw=np.load(out/(tag+'_RAYS.npy'),mmap_mode='r')
    ix=[];ranges={};cursor=0
    for n in names:
        st,m=meta[n];L=len(tab[n])
        assert L==len(data['arms'][n]['commands']) and 0<=L<=m
        ranges[n]=[cursor,L];cursor+=L;ix.extend(range(st,st+L))
    assert cursor==4975 and len(set(ix))==cursor
    resource(out);y=np.concatenate([tab[n] for n in names]);pose=y[:,:7];native=y[:,7:55];who=y[:,55:]
    w=np.column_stack((pose,engine(pose,cold)))
    q,v=np.split(raw[ix],2,axis=1)
    geom,qpred,vpred=map(split,(w,q,v))
    D,G,K=geom;Qd,Qr,Qk=qpred;Vd,Vr,Vk=vpred
    def count(u):return int(np.count_nonzero(u))
    ok=Qr==G;vk=Vr==G
    human=(who==0)|(who==1);clear=native==6.;other=~(human|clear)
    bad=human&((who!=G)|(np.abs(native-D)>1e-9))|clear&(G!=-1)
    def stats(idx):
        row=np.asarray(idx,dtype=int);n=len(row);t=n*48
        def sum0(values):return math.fsum(values.ravel()) if cold else float(np.sum(values))
        return dict(frames=n,rays=t,mae=[sum0(abs(z[row]-D[row]))/t if t else None for z in (Qd,Vd)],
          wrong=[count(~mask[row]) for mask in (ok,vk)],exits=[count(z[row]==2) for z in (K,Qk,Vk)],
          fixed=count(~ok[row]&vk[row]),lost=count(ok[row]&~vk[row]),
          human=count(human[row]),clear=count(clear[row]),other=count(other[row]),unexplained=count(bad[row]),
          unresolved_bg=count(other[row]&(D[row]<6.)),miss=[count((r[row]<0)&(G[row]>=0)) for r in (Qr,Vr)],
          phantom=[count((r[row]>=0)&(G[row]<0)) for r in (Qr,Vr)])
    arms={n:dict(offset=j,**stats(range(j,j+l))) for n,(j,l) in ranges.items()}
    full=stats(np.arange(cursor))
    assert sum(u['rays'] for u in arms.values())==full['rays'] and full['wrong'][1]==full['wrong'][0]-full['fixed']+full['lost']
    focus={}
    for code,(n,b,packet) in info['focus'].items():
        st,m=ranges[n];idx=st+b-2;assert 2<=b<=m+1
        beams=[*range(8),*range(38,48)] if code=='D6' else [32]
        entries=[]
        for j in beams:
            role0=int(G[idx,j] if code=='D6' else Qr[idx,j])
            native_role=int(who[idx,j]);native_d=float(native[idx,j])
            ret=dict(beam=j,role=role0,observed=native_d,observed_role=native_role,packet_m=6*float(packet[j]),
                agreement=bool(np.float32(Qd[idx,j]/6)==np.float32(packet[j])),
                exact_witness=bool(not bad[idx,j] and not other[idx,j]),
                distance=[float(x[idx,j]) for x in (D,Qd,Vd)],winner=[int(x[idx,j]) for x in (G,Qr,Vr)],
                root=[int(x[idx,j]) for x in (K,Qk,Vk)],restored=bool(vk[idx,j] and not bad[idx,j] and not other[idx,j]),
                hypothesis=False,certificate=False)
            if role0>=0:
                aa,qq,phi=margins(w[idx,:7],q[idx,:7],role0,j,cold)
                s0=3+2*role0
                if cold:
                    z=(complex(*v[idx,s0:s0+2])-complex(*v[idx,:2]))*np.exp(-1j*v[idx,2])-.48
                    h=z*np.exp(-1j*AZ[j]);mv=abs(h-min(6.,max(0.,h.real)))-.22;shift=abs(z-complex(*qq[4:]))
                else:
                    h0=v[idx,2];c=math.cos(h0);sn=math.sin(h0)
                    vec=(v[idx,s0:s0+2]-v[idx,:2])@np.array([[c,-sn],[sn,c]])-[.48,0]
                    shift=np.linalg.norm(vec-qq[4:]);u=np.array([np.cos(AZ[j]),np.sin(AZ[j])])
                    mv=np.linalg.norm(vec-u*(vec@u).clip(0,6))-.22
                bound=abs(qq[0])-shift
                assert abs(mv-qq[0])<=shift+1e-9
                if code=='D6':
                    test=(native_role==role0 and aa[1]<0 and K[idx,j]==2 and qq[1]>0 and Qr[idx,j]==-1)
                else:
                    test=(native_d==6 and G[idx,j]<0 and Qr[idx,j]==role0 and aa[1]>0 and qq[1]>0 and
                          0<aa[2]<6 and 0<qq[2]<6 and aa[3]>0 and qq[3]<=0)
                ret.update(hypothesis=bool(test and ret['exact_witness'] and ret['agreement']),actual=aa.tolist(),
                       predicted=qq.tolist(),parts=phi,V_margin=float(mv),shift=float(shift),residual=float(bound),
                       certificate=bool(bound>1.e-9 and aa[0]*qq[0]<0))
            entries.append(ret)
        focus[code]=dict(arm=n,beat=b,items=entries,passed=all(e['hypothesis'] for e in entries),
          certified=sum(e['certificate'] for e in entries),restored=sum(e['restored'] for e in entries),
          agreement=sum(e['agreement'] for e in entries))
    watched={}
    tracks={}
    for f,group in data['groups'].items():
        rows=tracks[f]={}
        for k,d in group.items():
            if not d['valid']:
                rows[k]=dict(valid=False);continue
            z=[u for n in d['names'] for u in range(ranges[n][0],sum(ranges[n]))]
            rows[k]=dict(valid=True,complete=d['complete'],**stats(z))
            name=f+'/'+k
            if name in s['six'] or name in s['one'] or name in s['keep'] or name in s['repair'] or name in s['windows'] or (f=='registered' and k in data['cases']):
                watched[name]=dict(**rows[k],ordered=d['right'][-1] if d['complete'] else None)
    tests=dict(geometry=all(f['passed'] for f in focus.values()),strict_mae=full['mae'][1]<full['mae'][0],
               complete_recovery=sum(f['restored'] for f in focus.values())==19,
               zero_lost=full['lost']==0,matched_packets=sum(f['agreement'] for f in focus.values())==19)
    inherited=dict(risk=s['risk'],keep=s['keep'],repair=s['repair'],six=s['six'],one=s['one'],
       counts={k:[x['total'],x['n'],x['correct'][-1]] for k,x in s['tables'].items()})
    buf=np.column_stack((ix,w,native,who))
    assert buf.shape==(4975,296)
    return dict(data=dict(arms=arms,groups=tracks,columns='forecast row, witness scene plus two roles as forecast, 48 native rays, 48 native roles'),
      summary=dict(full=full,focus=focus,tests=tests,watched=watched,inherited=inherited,
       actor_authorized=False,candidate=all(v for k,v in tests.items() if k!='geometry')),arrays=save(out,role+'_LABEL',buf))
