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
from t1257_score import audit,order,changes,FOCUS,ranking,sg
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

Z=R/'t1257a_score_continuation'
def decode(jobs,cold,out):
    assert not cold and (out/'INDEPENDENT.json').exists()
    result={}
    for j,job in enumerate(jobs):
        if j%5==0:resource(out)
        _,n,N,evt,q,w,surface,gaps,_=native(job,False)
        result[n]=(N,evt,q,surface,gaps,w)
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
    real_steer=real if cold else real[:-1,[7,9]]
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
    if cold:
        stored=mmap(Z/'INDEPENDENT_MEASURED.npy')
        cuts=load(A/'INDEPENDENT.json')['data']['arms']
        assert stored.shape==(547521,6)
        rows={};cursor=0
        for i,n,k,*_ in jobs:
            N=old['arms'][n]['actual'];ev=old['arms'][n]['event'];K=cuts[n]['L']
            assert N==cuts[n]['N'] and ev==cuts[n]['actual'] and K==min(N,fc[n]['case']['stop'])
            table=stored[cursor:cursor+N];cursor+=N
            assert len(table)==N and np.isfinite(table).all()
            geom=np.stack([table[:,:2],table[:,2:4]],axis=-1)
            assert np.all(geom[K:,:,1]>=0) and np.array_equal(geom[:K,0,1]>=0,geom[:K,1,1]>=0)
            assert hit(geom[:K,:,0],True)==cuts[n]['events'][3] and first(geom[:K,:,0]<50.,True)==cuts[n]['first50'][3]
            rows[n]=Log(N=N,event=ev,real=table[:,4:6],geom=geom,archive=K,probes=int(np.count_nonzero(geom[:K,0,1]>=0)))
        assert cursor==len(stored)
    else:
        rows={n:y for group in parallel(out,name,False,jobs,True) for n,y in group.items()}
        gpu_truth(rows,out)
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
        item['start']=ptr;arms[n]=item;tables.append(arr) if not cold else None;ptr+=N;ticks+=N+100*k
    assert ticks==907121 and not rows and ptr<=610*1300
    data=dict(arms=arms,ticks=ticks,steps=ptr,versions=['P','H','R'],part_order=['body','RL','RR','FL','FR'])
    for f in ('pairs','registered','squares'):
        data[f]={k:order(v,arms,cold,f=='squares') for k,v in old[f].items()}
        # Collected data have no reference to native logs in the readback route.
    arrays={} if cold else save(out,name+'_MEASURED',np.concatenate(tables))
    if cold:check_rows(data,stored,pred,fc,index,banks)
    return data,arrays,collect(data,cold),dict(from_archive=arch,probes=probes,tail=tail)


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
    prior=load(Y/'RESULT.json')['summary']['all']
    prev=load(X/'RESULT.json')['summary']['keys']
    for side in ('front','rear'):assert prev[side+'_lost']==prior[side+'_clock']['lost'][1]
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


def check_rows(data,stored,pred,fc,index,banks):
    for n,r in data['arms'].items():
        if not r['valid']:continue
        i=r['start'];N=r['ends'][2];v=index[n];m=r['m']
        y=stored[i:i+N]
        warn=y[:,:2]<50.
        assert r['first50'][2]==np.where(warn.any(0),warn.argmax(0)+1,0).tolist()
        assert r['first50'][0]==fc[n]['case']['first50'] and r['first50'][1]==v['case']['first50']
        assert r['same_clock']==[(r['events'][i]==r['events'][2] and r['ends'][i]==N) for i in range(2)]
        base=banks[0][v['i']] if v['index'] is None else banks[1][v['index']]
        q=np.stack([base[:m,[7,9]],pred[v['start']:v['start']+m,4:6]])
        assert np.max(abs(abs(q-y[:m,4:6]).sum(1)-np.array(r['sae_rad'])))<=1.e-9
    for key in ('pairs','registered'):
        for r in data[key].values():
            if r['valid']:
                z=[data['arms'][n] for n in r['names']]
                values=np.asarray([[2 if q['safe'][i] else int(q['events'][i]=='none') for i in range(2)] for q in z])
                assert np.sign(values[1]-values[0]).tolist()==r['s']
