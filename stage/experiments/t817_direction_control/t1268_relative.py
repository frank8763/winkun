"""Post-seal only. Endpoint telescope, common versus relative displacement."""
from t1268_track import *
from collections import Counter,defaultdict
PRE=R/'t1267_coherent_reward'
A=R/'t1244_beat_drift'
B=R/'t1244a_score_continuation'
C=R/'t1266_fork_endpoints'
U=R/'t1261_order_compatibility'
def sg(y):return int(y>1e-10)-int(y< -1e-10)
def recover(role,tag,cold,arms):
    real=load(C/(role+'.json'))['data']['actual']
    plan=load(A/(tag+'.json'))['arms']
    saved=np.load(A/(tag+'.npy'),mmap_mode='r',allow_pickle=False)
    err=load(B/(role+'.json'))['arms']
    assert set(real)==set(err)==set(arms)
    table={};worst=0.;count=0
    for n,obs in real.items():
        h=plan[n];v=err[n]['beats'];N=len(obs)
        assert N<=len(v)
        if N==0:table[n]=dict(real=[],commands=[]);continue
        ix=h['index'];count+=N
        assert all(o['end']==100*j for j,o in enumerate(v[:N],1))
        if cold:
            cur=[0.]*5;track=[];cmd=[]
            for j,y in enumerate(v[:N],1):
                target=saved[ix,100*j]
                b=[y['x']-y['along'][3],*y['wheels'],*y['targets']]
                cur=[m+t for m,t in zip(cur,b)]
                q=[float(target[l]-t) for l,t in zip([5,3,4,6,7],cur)]
                a,u=[x-z for x,z in zip(h['actions'][j-1],y['action_delta'])]
                cmd.append([a,u]);beta=.9*math.tan(math.radians(25)*u)
                prev=track[-1][5:7] if track else [0.,0.]
                for i,sign in enumerate([-1,1]):
                    worst=max(worst,abs(q[3+i]-prev[i]-30*(1+a)**2*(1+sign*beta)))
                track.append(obs[j-1][:2]+q)
        else:
            source=saved[ix,100:100*N+1:100]
            # Independent decomposition of body travel via mean wheel and body minus wheel.
            w=np.array([z['wheels'] for z in v[:N]])
            body=w.mean(1)+np.array([z['along'][2] for z in v[:N]])
            u=np.column_stack([body,w,[z['targets'] for z in v[:N]]])
            q=source[:,[5,3,4,6,7]]-np.cumsum(u,0)
            cmd=np.subtract(h['actions'][:N],[z['action_delta'] for z in v[:N]])
            speed=5*((1+cmd[:,0])/2)**2;dif=speed*.27/.3*np.tan(cmd[:,1]*(25*math.pi/180))
            nom=np.column_stack((speed-dif,speed+dif))*24
            worst=max(worst,float(abs(nom-np.diff(np.vstack(([0.,0.],q[:,3:5])),axis=0)).max()))
            track=np.column_stack((np.array(obs)[:,:2],q)).tolist();cmd=cmd.tolist()
        assert np.max(np.abs(cmd))<=1.+1e-10
        table[n]=dict(real=track,commands=cmd)
    assert count==5297 and worst<1e-9,worst
    return table,count,worst
def scalar_path(x):
    paths,actual,goal=x
    co=[1,-1,-1,1] if len(paths)==4 else [-1,1]
    def ct(vals):return math.fsum(c*v for c,v in zip(co,vals))
    rows=[]
    for pred,real in zip(zip(*paths),zip(*actual),strict=True):
        vals=[];weights=[];progress=[]
        for p,q in zip(pred,real):
            x,y,i,j,b,l,r,u,v,k=p
            xx,yy,bb,ll,rr,uu,vv=q
            wheel=((ll-l)+(rr-r))*.5;drive=((uu-u)+(vv-v))*.5
            body=bb-b;long=xx-i
            vals.append([drive,wheel-drive,body-wheel,long-body,i-x,yy-y])
            a=complex(*goal)-complex(x,y);z=complex(*goal)-complex(xx,yy)
            h=.08*(a+z)/(abs(a)+abs(z)) if abs(a)+abs(z) else 0j
            weights.append([h.real,h.imag])
            progress.append([.08*(abs(complex(*goal))-abs(z)),.08*(abs(complex(*goal))-abs(a)),k])
        common=[math.fsum(q)/len(vals) for q in zip(*vals)]
        comp=[ct((v[k]-common[k])*w[int(k==5)] for v,w in zip(vals,weights)) for k in range(6)]
        cx=math.fsum(common[:5])*ct(z[0] for z in weights)
        cy=common[5]*ct(z[1] for z in weights)
        rel=math.fsum(comp[:5]);dy=comp[5]+cy
        rp,dp,kp=[ct(a) for a in zip(*progress)]
        assert abs(rel+cx+dy-rp+dp)<1e-9
        rows.append([rp,dp,kp,rel,cx,dy,*comp,cy,*[ct(v) for v in zip(*vals)]])
    return rows
def tensor_paths(items):
    import torch as t
    a,b,g=[t.tensor(z,device='cuda',dtype=t.float64) for z in zip(*items)]
    contrast=t.tensor([-1.,1.] if a.shape[1]==2 else [1.,-1.,-1.,1.],device='cuda',dtype=t.float64)
    def signed(y):return (y*contrast[None,:,None,None]).sum(dim=1)
    gx=g[:,None,None,:];u=gx-a[:,:,:,:2];v=gx-b[:,:,:,:2]
    def length(q):return q.norm(dim=-1,keepdim=True)
    denom=length(u)+length(v)
    w=t.where(denom>0,.08*(u+v)/denom,t.zeros_like(u))
    def levels(xx,body,l,r,s,h):
        m=(s+h)*.5;j=(l+r)*.5
        return t.stack((m,j-m,body-j,xx-body),-1)
    x,y,i,_,body,l,r,s,h,k=a.unbind(-1)
    xx,yy,bb,ll,rr,ss,hh=b.unbind(-1)
    residual=levels(xx,bb,ll,rr,ss,hh)-levels(i,body,l,r,s,h)
    diff=t.cat((residual,(i-x).unsqueeze(-1),(yy-y).unsqueeze(-1)),3)
    weight=w[:,:,:,[0,0,0,0,0,1]]
    c=diff.mean(1,keepdim=True)
    shared=signed(c*weight);centered=signed((diff-c)*weight)
    rx=centered[:,:,:5].sum(2,keepdim=True);cx=shared[:,:,:5].sum(2,keepdim=True)
    sy=shared[:,:,5:6];dy=sy+centered[:,:,5:6]
    rg=.08*signed(length(gx)-length(v));dg=.08*signed(length(gx)-length(u))
    assert float(abs(rg-dg-rx-cx-dy).max())<1e-9
    return t.cat((rg,dg,signed(k.unsqueeze(3)),rx,cx,dy,centered,sy,signed(diff)),2).tolist()
def outcome(values,realT,firstT,base,truth,cold):
    first,last=values[0],values[-1]
    if cold:later=[a-b for a,b in zip(last,first)]
    else:later=np.subtract(last,first).tolist()
    def parts(z,p):
        q,d,k,r,c,y=z[:6]
        residual=p-q;other=d-k
        assert abs(p-k-(r+c+y+residual+other))<1e-9
        return [p,k,p-k,r,c,y,residual,other]
    st=parts(first,firstT);en=parts(last,realT);rest=parts(later,realT-firstT)
    delta=rest[3]
    margin=abs(delta)-math.fsum(abs(z) for z in (st[3],*en[4:]))
    right=sg(base+delta)*sg(truth)>0
    full=sg(en[2])*sg(delta)>0 and margin>1e-10 and right
    return dict(series=values,first=st,later=rest,total=en,relative_terms=later[6:11],relative_mm=later[13:18],
                margin=margin,would_be=base+delta,corrected=right,supports=full)
def table_score(g,cold):
    keys=sorted(k for k,w in g.items() if w.get('complete'))
    if cold:
        mae=[math.fsum(abs(g[k]['Q'][j]-g[k]['truth']) for k in keys)/len(keys) for j in range(8)]
        sets=[{k for k in keys if sg(g[k]['Q'][j])*sg(g[k]['truth'])==1} for j in range(8)]
    else:
        import torch as t
        x=t.tensor([g[k]['Q'] for k in keys],device='cuda',dtype=t.float64)
        y=t.tensor([g[k]['truth'] for k in keys],device='cuda',dtype=t.float64)[:,None]
        mae=(x-y).abs().mean(0).tolist()
        ok=((x>1e-10)&(y>1e-10))|((x< -1e-10)&(y< -1e-10))
        sets=[{k for k,v in zip(keys,col) if v} for col in ok.T.tolist()]
    for k in keys:assert [k in s for s in sets]==g[k]['right']
    delta={name:dict(fixed=sorted(sets[-1]-s),lost=sorted(s-sets[-1])) for name,s in zip('PDEMFHJ',sets)}
    subset={k:g[k]['path'] for k in keys if g[k]['coverage']=='full'}
    winners=Counter()
    for k,r in subset.items():
        m=max(map(abs,r['relative_terms']))
        w=[j for j,v in enumerate(r['relative_terms']) if m-abs(v)<=1e-9]
        winners[str(w[0]) if len(w)==1 else 'tie']+=1
    return dict(n=len(keys),total=len(g),correct=list(map(len,sets)),mae=mae,delta=delta,
      missing=sorted(k for k,w in g.items() if not w['valid']),short=sorted(k for k,v in g.items() if v['valid'] and not v['complete']),
      wrong=sorted(set(keys)-sets[-1]),protected=not any(v['lost'] for v in delta.values()) and mae[-1]<=min(mae[:-1]),
      coverage=dict(Counter(g[k]['coverage'] for k in keys)),dominant=dict(winners),
      mechanism=sum(v['supports'] for v in subset.values()),available=len(subset),
      cf_fixed=sorted(k for k,v in subset.items() if v['corrected'] and k not in sets[-1]),
      cf_lost=sorted(k for k,v in subset.items() if not v['corrected'] and k in sets[-1]))
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    fc=load(out/(tag+'.json'))['data'];arms=fc['arms']
    actual,count,check=recover(role,tag,cold,arms)
    real=load(U/(role+'.json'))['data']['arms']
    old=load(PRE/(role+'.json'));prior=old['data']
    details={};errors=[]
    for n,r in arms.items():
        truth=real[n];q=prior['arms'][n]
        assert len(actual[n]['real'])<=truth['length']//100
        assert abs(truth['ten'][6]-q['ten'][0][6])<1e-9 and r['ten'][6]==q['ten'][2][6]
        errors.append(abs(r['ten'][6]-truth['ten'][6]))
        details[n]=dict(**actual[n],**{k:q[k] for k in ('actual_first_absolute','actual_mm','safety','roles','first50_fork','mm_fork','lengths')})
    result={};tables={}
    for key,rows in fc['groups'].items():
        g=result[key]={};pool=defaultdict(list)
        for k,v in rows.items():
            ns=v['names'];r=prior['groups'][key][k]
            assert ns==r['names'] and v['valid']==r['valid']
            z=g[k]=dict(names=ns,valid=v['valid'])
            if not v['valid']:continue
            co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            def calc(field):
                data=[real[n][field] for n in ns]
                return math.fsum(c*a for c,a in zip(co,data)) if cold else float(np.dot(data,co))
            truth=calc('G');assert abs(truth-r['truth'])<=1e-9
            lengths=[real[n]['length'] for n in ns];L=lengths[0]//100
            assert abs(v['ten'][0]-r['ten'][2][0]+r['Q'][5]-v['K'])<=1e-9
            z.update(complete=r['complete'],Q=r['Q']+[v['K']],truth=truth,lengths=lengths,
              K_ten=v['ten'],actual_ten=r['ten'][0],first_real=calc('P1'))
            if key!='squares':
                z.update({l:r[l] for l in ('s','pred_s','kind','support','real_conflict')})
            if not z['complete']:z['coverage']='short';continue
            z['right']=r['right']+[sg(v['K'])*sg(truth)>0]
            if not v['same']:state='different_history_or_goal'
            elif len(set(lengths))!=1:state='unequal_length'
            elif lengths[0]%100 or L<1:state='partial'
            elif any(len(actual[n]['real'])<L for n in ns):state='censored'
            else:state='full'
            z['coverage']=state
            if state=='full':
                cfg=([arms[n]['track'][:L] for n in ns],[actual[n]['real'][:L] for n in ns],arms[ns[0]]['goal'])
                pool[L].append((k,cfg))
        for L,items in pool.items():
            keys,batch=zip(*items)
            output=list(map(scalar_path,batch)) if cold else tensor_paths(batch)
            for k,values in zip(keys,output,strict=True):
                z=g[k]
                z['path']=outcome(values,z['actual_ten'][0],z['first_real'],z['Q'][-1],z['truth'],cold)
                assert abs(z['K_ten'][0]-values[-1][2])<=1e-9
        b=tables[key]=table_score(g,cold);o=old['summary']['tables'][key]
        assert b['correct'][:7]==o['correct'] and b['missing']==o['missing'] and b['short']==o['short']
    ordered={k:v for k,v in result['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==prior['cases'] and len(cases)==13 and all(v['s']==v['pred_s'] and not v['support'] for v in cases.values())
    assert len(ordered)==58 and sum(bool(v['support']) for v in ordered.values())==2 and sum(bool(v['real_conflict']) for v in ordered.values())==46
    risk=old['summary']['risk'].copy()
    risk['K_conflicts']=sum(r['pred_s']*sg(r['Q'][-1])<0 for r in ordered.values())
    for name,rule in [('permit',lambda v:v['safety']==[True,False]),('reject',lambda v:v['safety']==[False,True]),
               ('conversion',lambda v:v['roles']==['front','rear']),('classification',lambda v:v['safety'][0]==v['safety'][1])]:
        assert sum(rule(v) for v in details.values())==risk[name]
    def right(k):return result['pairs'][k]['right'][-1]
    focus=['F6:T1109-F0003-W1-V0-B2','F6:T1109-F0006-W1-V0-B2','N6:T1109-F0004-W1-V0-B1']
    blocks={k:result['pairs'][k].get('path',{}).get('supports',False) for k in ('0','22')}
    near=math.fsum(errors)/len(errors) if cold else float(np.mean(errors))
    p,r,t=[tables[k] for k in ('pairs','registered','squares')]
    tests=dict(primary=p['n']==170 and p['correct'][-1]>=162 and p['protected'],
        registered=r['n']==404 and r['correct'][-1]>=402 and r['protected'],
        interaction=t['n']==64 and t['correct'][-1]*100>=95*64 and all(not o['lost'] for o in t['delta'].values()),
        focus=all(right(k) for k in ('6','12','37','86','94','0','22','53','110')) and all(result['registered'][k]['right'][-1] for k in focus),
        timeout=sum(right(k) for k in ('0','18','22','102'))>=2,near=near<=min(old['summary']['near']))
    return dict(arms=details,groups=result,cases=sorted(cases),estimate_order='P D E M F H J K',
         real_columns='x y body wheel_L wheel_R nominal_L nominal_R',path_columns='actual K difference relative_X shared_X Y actual_minus_geometry D_geometry_minus_K',
         series_columns='R_geom D_geom K rel_X shared_X Y drive tracking body_wheel projection chord rel_Y shared_Y dx_drive dx_tracking dx_body_wheel dx_projection dx_chord dy',
         component_order='drive tracking body_wheel projection chord'),dict(tables=tables,tests=tests,near=near,risk=risk,
         mechanism=blocks,hypothesis=all(blocks.values()),candidate=all(tests.values()),actor_authorized=False,
         command_error_mm=check,endpoints=count)
