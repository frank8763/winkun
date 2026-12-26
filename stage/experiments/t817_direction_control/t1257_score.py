"""Sealed train-only evaluation. H is an observation-driven readout, never a vehicle intervention."""
from t1178_control import *
from t1240_response import resource
from t1243_score import cards
from t1243_geometry import hit,first
from t1252_score import decode,gpu_truth,sg,ranking
from t1250_clock import cross
from t1253_shape import sources,path,mmap
from t1257_shape import P,J,save
import numpy as np, math
Y=R/'t1255_tilt_prefix'
X=R/'t1256_lateral_prefix'
FOCUS=[('t1137_hold','slot8','F0012-W0-V0_M-B2',0,1),('t1137_hold','slot8','F0012-W0-V0_O-B1',0,0),
       ('t1110_natural','slot13','F0013-W0-V1-B3',1,None)]

def arm(n,v,p,r,raw,tr,prev,qt,cold):
    N,evt,real,surface,gaps,mm,geo=raw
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
                a=j-1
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

def order(v,arms,cold,square):
    x={k:v[k] for k in ('names','valid','complete','kind','supported','truth') if k in v}
    if not v['valid']:return x
    sub=[arms[n] for n in v['names']]
    if square:G=[cross([a['G'][i] for a in sub],cold) for i in (0,1)]
    else:
        a,b=sub
        G=[b['G'][i]-a['G'][i] for i in [0,1]] if cold else np.diff(np.array([a['G'],b['G']]),axis=0)[0].tolist()
        if cold:
            orient=[int(b['safe'][i])-int(a['safe'][i]) or int(a['events'][i]!='none')-int(b['events'][i]!='none') for i in [0,1]]
        else:
            ranks=[[2 if t['safe'][i] else int(t['events'][i]=='none') for i in [0,1]] for t in sub]
            orient=np.sign(np.diff(np.array(ranks),axis=0)[0]).tolist()
        h=v['actual']
        x.update(s=orient,target=h['s'],conflict=h['conflict'],length=h['length'],pred_conflict=[u*sg(g)<0 for u,g in zip(orient,G)])
        assert orient[0]==v['s'][1]
    assert abs(G[0]-v['G'][1])<=1.e-9
    x.update(G=G,prior_loss=bool(v['right'][0] and not v['right'][1]),right=[sg(q)*sg(x['truth'])==1 for q in G])
    assert x['right'][0]==v['right'][1]
    return x

def score(src,out,cold,parallel):
    name='INDEPENDENT' if cold else 'MAIN';tag='FORECAST' if cold else 'MAIN_FORECAST'
    verify(load(out/'SEAL.json')['files'])
    book=cards(src);index=load(out/(tag+'.json'))['index']
    old=load(P/(name+'.json'))['data'];fc=load(P/(tag+'.json'))['records']
    off0=load(X/(tag+'.json'))['index'];zz=mmap(J/(tag+'_FIVE.npy'))
    pred=mmap(out/(tag+'_TRACE.npy'));banks=sources(tag)
    jobs=[];arms={}
    for n,v in sorted(index.items()):
        k,f=src['tasks'][n];assert v['valid']==old['arms'][n]['valid']==fc[n]['valid']
        if not v['valid']:arms[n]=dict(valid=False);continue
        jobs.append((v['i'],n,k,f,book[n],(18-k)*100))
    assert len(jobs)==610
    rows={n:y for group in parallel(out,name,cold,jobs,True) for n,y in group.items()}
    if not cold:gpu_truth(rows,out)
    ptr=0;ticks=0;tables=[]
    for j,(i,n,k,*_) in enumerate(jobs):
        if j%30==0:resource(out)
        v=index[n];p=fc[n]['case'];raw=rows.pop(n);N=raw[0]
        s=v['start'];u=off0[n]['start'];T=p['stop'];assert T==off0[n]['T']
        qt=path(banks,i,v['index'],v['length'],cold)
        item,arr=arm(n,v,p,old['arms'][n],raw,pred[s:s+v['length']],zz[u:u+T],qt,cold)
        item['start']=ptr;arms[n]=item;tables.append(arr);ptr+=N;ticks+=N+100*k
    assert ticks==907121 and not rows and ptr<=610*1300
    data=dict(arms=arms,ticks=ticks,steps=ptr,versions=['P','H','R'],part_order=['body','RL','RR','FL','FR'])
    for f in ('pairs','registered','squares'):
        data[f]={k:order(v,arms,cold,f=='squares') for k,v in old[f].items()}
    return data,save(out,name+'_MEASURED',np.concatenate(tables)),collect(data,cold)

def changes(pool,func,cold):
    names=sorted(pool)
    if cold:
        good=[{n for n in names if func(pool[n],i)} for i in (0,1)]
    else:
        matrix=np.asarray([[func(pool[n],i) for n in names] for i in (0,1)],dtype=bool)
        good=[{names[j] for j in np.flatnonzero(y)} for y in matrix]
    p,h=good
    return dict(n=len(names),correct=[len(p),len(h)],fixed=sorted(h-p),lost=sorted(p-h),remaining=sorted(set(names)-h))

def collect(d,cold):
    a={n:v for n,v in d['arms'].items() if v['valid']}
    stats={}
    for k in ('role','exact','safe','first50','common_first'):
        if k=='role':fn=lambda v,i:v['events'][i]==v['events'][2]
        elif k=='exact':fn=lambda v,i:v['same_clock'][i]
        elif k=='safe':fn=lambda v,i:v['safe'][i]==v['safe'][2]
        else:
            for j,side in enumerate(('front','rear')):
                for kind in ('clock','state'):
                    op=bool if kind=='state' else int
                    stats[k+'_'+side+'_'+kind]=changes(a,lambda v,i:op(v[k][i][j])==op(v[k][2][j]),cold)
            continue
        stats[k]=changes(a,fn,cold)
    censor={}
    for j,side in enumerate(('front','rear')):
        censor[side]=[sum(not v['first50'][i][j] and v['events'][i]!='none' and v['ends'][i]<1800-100*v['k'] for v in a.values()) for i in range(3)]
    for field,op in [('permit',lambda v,i:v['safe'][i] and not v['safe'][2]),('reject',lambda v,i:not v['safe'][i] and v['safe'][2]),
           ('converted',lambda v,i:v['events'][2]=='rear' and v['events'][i]=='front'),
           ('new_front',lambda v,i:v['events'][0]=='rear' and v['events'][i]=='front')]:
        stats[field]=[sorted(n for n,v in a.items() if op(v,i)) for i in (0,1)]
    positions=sum(v['m'] for v in a.values())
    if cold:
        mae=[[1000*math.fsum(v['sae_rad'][j][c] for v in a.values())/positions for c in (0,1)] for j in (0,1)]
    else:mae=(np.sum([v['sae_rad'] for v in a.values()],axis=0)*1000/positions).tolist()
    focus={}
    for directory,slot,arm_id,who,col in FOCUS:
        names=[n for n in a if n.startswith('6|') and n.endswith('/'+directory+'/physical/'+slot+'/T1109-'+arm_id)]
        assert len(names)==1
        n=names[0];v=a[n];clock=[u[who] for u in v['first50']]
        t=min((q for q in [clock[0],clock[2]] if q),default=0)
        p=v['points'].get(('front','rear')[who]+str(t))
        better=None if col is None else bool(p and abs(p['error_mrad'][1][col])<abs(p['error_mrad'][0][col]))
        focus[arm_id]=dict(name=n,clock=clock,point=p,wheel=col,better=better,fixed=clock[0]!=clock[2]==clock[1],
            correction_mrad=[1000*q for q in v['b_rad']])
    prev=load(Y/'RESULT.json')['summary']['keys']
    track={side:{n:[v[i] for v in a[n]['first50']] for n in prev[side+'_lost']} for i,side in enumerate(('front','rear'))}
    old=load(X/'RESULT.json')['summary']['keys']
    groups={tag:{n:dict(ends=a[n]['ends'],events=a[n]['events'],first50=a[n]['first50']) for n in old[tag]} for tag in ('old_errors','six','four')}
    primary={k:v for k,v in d['pairs'].items() if v['complete']}
    reg={k:v for k,v in d['registered'].items() if v['complete'] and min(v['length'])>=100}
    inter={k:v for k,v in d['squares'].items() if v['valid']}
    rank={k:ranking(rows) for k,rows in [('primary',primary),('registered',reg),('interaction',inter)]}
    safety={}
    for lab,pool in [('primary',primary),('registered',d['registered'])]+[(typ,{k:v for k,v in d['registered'].items() if v.get('kind')==typ}) for typ in ('loss','gain','collision')]:
        sub={k:v for k,v in pool.items() if v['valid'] and v['target']}
        score=changes(sub,lambda u,j:u['s'][j]==u['target'],cold)
        score.update(conflict=sum(u['conflict'] for u in sub.values()),
                     support=sum(int(bool(u.get('supported',False))) for u in sub.values()))
        safety[lab]=score
    alarm={k:changes({n:v for n,v in d[k].items() if v['valid']},lambda v,j:v['conflict']==v['pred_conflict'][j],cold) for k in ('pairs','registered')}
    protected={k:v for k,v in d['registered'].items() if v['valid'] and v['target'] and v.get('kind') in ('loss','gain')}
    gates=dict(front_both=all(z['fixed'] and z['better'] for z in focus.values() if z['wheel'] is not None),
       steer=all(x<y for x,y in zip(mae[1],mae[0])),
       keep_clocks=all(not stats['first50_'+side+'_clock']['lost'] for side in ('front','rear')),
       keep_states=all(not stats['first50_'+side+'_state']['lost'] for side in ('front','rear')),
       keep_contact=not stats['role']['lost'] and not stats['exact']['lost'],
       no_permit=not stats['permit'][1],no_conversion=not stats['converted'][1] and not stats['new_front'][1],
       protection=safety['loss']['correct'][1]==4 and safety['gain']['correct'][1]==9,
       no_rank_loss=all(not v['lost'] for v in rank.values()),no_safety_loss=all(not v['lost'] for v in safety.values()),
       valid_R=all(v['projection_matches'] for v in a.values()))
    return dict(n=len(a),unreported_at_early_stop=censor,missing=len(d['arms'])-len(a),positions=positions,mae_mrad=mae,stats=stats,focus=focus,
          prior_six_alerts=track,groups=groups,rank=rank,risk=safety,alarm=alarm,protected=protected,
          missing_sets=[sum(not v['valid'] for v in d[f].values()) for f in ('pairs','registered','squares')],
          changed_stop=sum(v['recomputed'] for v in a.values()),class_geometry_disagree=sorted(n for n,v in a.items() if v['measured_clear']!=v['safe'][2]),
          native_projection_errors=sorted(n for n,v in a.items() if not v['projection_matches']),gates=gates,hypothesis=all(gates.values()),actor_authorized=False)

def audit(d,s):
    assert len(d['arms'])==672 and s['n']==610 and s['missing']==62 and d['ticks']==907121
    assert s['missing_sets']==[20,42,6] and s['stats']['role']['correct'][0]==604
    assert [len(d[k]) for k in ('pairs','registered','squares')]==[192,448,64]
    for k,den,orig in [('primary',170,159),('registered',404,397),('interaction',58,52)]:
        r=s['rank'][k];assert r['n']==den and r['correct'][0]==orig
    for k,n,orig in [('primary',26,24),('registered',58,55),('loss',4,4),('gain',9,9),('collision',45,42)]:
        assert s['risk'][k]['n']==n and s['risk'][k]['correct'][0]==orig
    assert s['risk']['registered']['support']==2 and s['risk']['registered']['conflict']==46
    assert len(s['groups']['six'])==6 and len(s['groups']['four'])==4 and len(s['groups']['old_errors'])==2
    assert len(s['focus'])==3 and len(s['protected'])==13 and sum(map(len,s['prior_six_alerts'].values()))==6
    for score in [*s['risk'].values(),*s['rank'].values(),*[v for v in s['stats'].values() if isinstance(v,dict)]]:
        assert score['correct'][1]==score['correct'][0]+len(score['fixed'])-len(score['lost'])
    assert s['hypothesis']==all(s['gates'].values()) and not s['actor_authorized']
