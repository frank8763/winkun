"""T1245. Only imported for scoring after forecast and readout seals."""
from t1178_control import *
import t1242_score as prior
import numpy as np, gzip, itertools, math, cmath
A=R/'t1242_remainder'
COLS=['x_mm','y_mm','yaw_mrad','left_mm','right_mm','steerL_mrad','steerR_mrad']
def sample(job,cold):
    n,k,folder,L=job
    start=100*k
    offsets=[-1,0]+list(range(100,min(L,200)+1,100))
    with gzip.open(ROOT/folder/'ticks.jsonl.gz','rb') as f:
        if cold:
            rows=[json.loads(raw) for i,raw in enumerate(itertools.islice(f,start+offsets[-1]),1)
                  if i-start in offsets]
        else:
            buf=list(itertools.islice(f,start-2,start+offsets[-1]))
            rows=[json.loads(buf[j+1]) for j in offsets]
    assert [r['step']-start for r in rows]==offsets and not any(r['contact'] for r in rows)
    return [r['qpos'][:13] for r in rows]
def plane(q):
    w,x,y,z=q[3:7]
    u=complex(1-2*(y*y+z*z),2*(w*z+x*y))
    return u/abs(u)
def scalar(q):
    ans=[]
    for a,b in zip(q,q[1:]):
        move=1000*complex(b[0]-a[0],b[1]-a[1])/plane(q[0])
        ans.append([move.real,move.imag,1000*cmath.phase(plane(b)/plane(a)),
                    120*(b[11]-a[11]),120*(b[12]-a[12]),1000*b[7],1000*b[9]])
    return ans
def vector(q):
    q=np.asarray(q)
    w,x,y,z=q[:,3:7].T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    c,s=np.cos(yaw[0]),np.sin(yaw[0])
    xy=np.diff(q[:,:2],axis=0)@np.array([[c,-s],[s,c]])*1000
    da=np.diff(yaw)
    return np.column_stack((xy,1000*np.arctan2(np.sin(da),np.cos(da)),
               120*np.diff(q[:,11:13],axis=0),1000*q[1:,[7,9]]))
def measure(q,tracks,spin,cold):
    if cold:
        actual=[(q[1][j]-q[0][j])/.002 for j in [11,12]]
        true=scalar(q[1:])
        err={key:[[float(b-a) for a,b in zip(t,y)] for t,y in zip(true,scalar(track.tolist()),strict=True)]
             for key,track in tracks.items()}
        noslip=[x/.12-a for x,a in zip(spin['u_after'][2:],actual)]
        speed=[x-a for x,a in zip(spin['after'][2:],actual)]
    else:
        actual=np.diff(np.asarray(q[:2])[:,11:13],axis=0)[0]*500
        true=vector(q[1:])
        err={key:(vector(track)-true).tolist() for key,track in tracks.items()}
        noslip=(np.array(spin['u_after'][2:])/.12-actual).tolist()
        speed=(np.array(spin['after'][2:])-actual).tolist()
    return dict(rate_error=speed,zero_slip_error=noslip,beats=err)
def role_events(raw,z,k,cold):
    # The other person is not assigned a negative after a competing terminal event.
    off=k*100;end=raw['steps']-off;limit=min(end,z['stop'])
    obs=[]
    for j in (0,1):
        actual=raw['first'][j];a=None if actual is None else actual-off
        b=z['first'][j] or None
        if cold:
            x=a is not None and a<=limit
            y=b is not None and b<=limit
        else:
            x,y=(np.array([1801 if u is None else u for u in (a,b)])<=limit).tolist()
        state='prior' if a is not None and a<=0 else 'both' if x and y else 'miss' if x else 'false' if y else (
            'censored' if limit<1800-off or raw['end'] in ('front','rear') or any(z['hit']) else 'clear')
        obs.append(dict(actual=a,pred=b,common=limit,state=state))
    return obs
def score(src,fc,cold,out,parallel):
    role='INDEPENDENT' if cold else 'MAIN'
    data=prior.score(src,fc,cold)
    base=load(A/(role+'.json'))['data']
    original=load(prior.B/(role+'.json'))['findings']['arms']
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    ref=load(A/(tag+'.json'));verify(ref['arrays']);verify(fc['arrays'])
    assert ref['order']==fc['order']
    q={key:np.load(root/(tag+'.npy'),allow_pickle=False,mmap_mode='r') for key,root in [('old',A),('new',out)]}
    jobs=[]
    for n in fc['order']:
        k,path=src['tasks'][n]
        new=data['arms'][n];old=base['arms'][n];raw=original[path]
        assert new['valid'] and old['valid'] and new['contact']==old['contact'] and new['event']==old['event']
        L=raw['steps']-100*k-int(new['contact'] is not None)
        for p in (new,old):
            if p['pred_contact'] is not None:L=min(L,p['pred_contact']-1)
        assert L>=0
        jobs.append((n,k,path,L))
    shards=parallel(out,role,cold,jobs,True)
    rows={n:v for shard in shards for n,v in shard.items()}
    assert len(rows)==len(jobs)==610
    motion={}
    for i,(n,k,path,L) in enumerate(jobs):
        stop=100*(len(rows[n])-2)
        assert stop==min(L//100,2)*100
        tracks={key:a[i,:stop+1:100,:] for key,a in q.items()}
        z=fc['predictions'][n];old=base['arms'][n]
        t=motion[n]=measure(rows[n],tracks,z['spins'][-1],cold)
        t.update(common=L,old_error=old['failed_contact'],old_event=old['pred_event'],old_clock=old['pred_contact'],
                 roles=role_events(original[path],z['readout'],k,cold),
                 old_roles=role_events(original[path],ref['predictions'][n]['readout'],k,cold))
    for key,p in data['pairs'].items():
        old=base['pairs'][key]
        assert [p[j] for j in ('valid','kind','s')]==[old[j] for j in ('valid','kind','s')]
        if p['valid']:
            p.update(baseline=old['C'],moved=prior.sg(old['C'])!=prior.sg(p['C']))
            if p['s']:p['baseline_ok']=old['correct']
    data.update(motion=motion)
    return data
def collect(data):
    b=prior.collect(data)
    m=data['motion'];arms=data['arms'];pairs=data['pairs']
    old={n for n,r in m.items() if r['old_error']}
    new={n for n in m if arms[n]['failed_contact']}
    rear_miss,=[n for n in old if arms[n]['event']=='rear']
    rear_false,=[n for n in old if m[n]['old_event']=='rear']
    def avg(mat):return np.abs(np.asarray(mat)).mean(axis=0).tolist()
    rates={key:avg([r[key] for r in m.values()]) for key in ('rate_error','zero_slip_error')}
    beats=[]
    for j in [0,1]:
        z=[r['beats'] for r in m.values() if len(r['beats']['old'])>j]
        stats={key:avg([v[key][j] for v in z]) for key in ('old','new')}
        stats.update(full=len(z),short=len(m)-len(z))
        beats.append(stats)
    def better(n,j):
        v=m[n]['beats']
        return len(v['old'])>j and abs(v['new'][j][0])<abs(v['old'][j][0])
    def pairset(tag):
        g={n:v for n,v in pairs.items() if v['s'] and v['valid'] and tag in ('all',v['kind'])}
        a={n for n,v in g.items() if v['baseline_ok']}
        y={n for n,v in g.items() if v['correct']}
        return dict(n=len(g),old=len(a),new=len(y),kept=len(y&a),lost=sorted(a-y),fixed=sorted(y-a))
    pg={key:pairset(key) for key in ('all','gain','loss','collision')}
    roles={key:[{s:sum(r[key][j]['state']==s for r in m.values()) for s in
              ('prior','both','miss','false','censored','clear')} for j in [0,1]] for key in ['roles','old_roles']}
    gates=dict(left=beats[0]['new'][3]<beats[0]['old'][3],right=beats[0]['new'][4]<beats[0]['old'][4],
       rear_miss_x=better(rear_miss,0),rear_false_x=better(rear_false,1),
       rear_miss_fixed=rear_miss not in new,rear_false_fixed=rear_false not in new,no_new_errors=not (new-old),
       clear=not b['comparable']['permit_error'] and not b['comparable']['reject_error'],
       preserve=pg['all']['kept']==51 and pg['gain']['kept']==9 and pg['loss']['kept']==4)
    return dict(reference_T1241=b,vs_T1242=pg,counts_by_role=roles,unranked_moved=sum(not p['s'] and p.get('moved',False)
             for p in pairs.values()),rate_MAE_rad_s=rates,columns=COLS,beat_MAE=beats,
             rear_miss=rear_miss,rear_false=rear_false,fixed=sorted(old-new),lost=sorted(new-old),persistent=sorted(new&old),
             gates=gates,hypothesis=all(gates.values()))
def audit(data,summ):
    prior.audit(data,summ['reference_T1241'])
    m=data['motion'];p=data['pairs']
    assert len(m)==610 and sum(r['old_error'] for r in m.values())==8
    assert [summ['vs_T1242'][g]['old'] for g in ('all','gain','loss','collision')]==[51,9,4,38]
    for j,v in enumerate(summ['beat_MAE']):
        z=[r for r in m.values() if r['common']>=100*(j+1)]
        assert len(z)==v['full']
        for key in ('old','new'):
            for c,mae in enumerate(v[key]):
                assert abs(math.fsum(abs(r['beats'][key][j][c]) for r in z)/len(z)-mae)<=1e-9
    for name,key in [('fixed',(True,False)),('lost',(False,True)),('persistent',(True,True))]:
        assert summ[name]==sorted(n for n,r in m.items() if (r['old_error'],data['arms'][n]['failed_contact'])==key)
    for g,v in summ['vs_T1242'].items():
        z=[r for r in p.values() if r['s'] and r['valid'] and g in ('all',r['kind'])]
        assert v['kept']==sum(min(r['s']*r['baseline'],r['s']*r['C'])>1e-10 for r in z)
    assert all(sum(counts.values())==610 for rows in summ['counts_by_role'].values() for counts in rows)
