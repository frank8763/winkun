"""Independent pre-development freeze and final joint gate. No write to any previous cloud."""
from t1168_io import *
from t1165_compare import match
from collections import defaultdict,Counter
def compare(out,first,second):
    a,b=[load(out/(s+'.json')) for s in (first,second)]
    assert a['read_main'] is False and a['wall_ns']<load(out/(second+'_START.json'))['wall_ns']
    stat=dict(numeric=0,exact=0,max_error=0.,cold_first=True,independent=sha(out/(first+'.json')),main=sha(out/(second+'.json')))
    match(a['findings'],b['findings'],stat)
    return b['findings'],stat
def freeze(out):
    f,stat=compare(out,'INDEPENDENT','TRAIN')
    assert len(f['rows'])==2052 and len(f['pairs'])==858 and len(f['contrast'])==143
    table=load(R/'t1166_train_cover/INDEPENDENT.json')['findings']['table']
    cells={}
    for k,v in table.items():
        members=[]
        valid=[]
        for name in v['starts']:
            h,a,n,*_=f['rows'][name+'-B'+str(1000+int(k))+':5']
            assert a==v['a']
            members.append(name.split('-V')[0])
            if n==300:valid.append(name)
        assert v['worst']<RAD and len(set(members))==2
        cells[k]=[len({n.split('-V')[0] for n in valid}),sum(n.endswith('V0') for n in valid),valid]
    count=Counter()
    for key,v in f['rows'].items():
        group='full' if v[2]==300 else 'censored' if v[3]=='censored' else 'early'
        count[key.split(':')[-1]+'_'+group+'_'+v[3]]+=1
    by={}
    for label,which in [('all',None),('drive',['02','13']),('steer',['01','23']),('diagonal',['03','12'])]:
        vals=[s for k,s in f['pairs'].items() if which is None or k.split(':')[-1] in which]
        by[label]=dict(pairs=len(vals),G_ties=sum(x==0 for x,y,z in vals),safe50_diff=sum(y!=0 for x,y,z in vals),
                       safe50_conflict=sum(x*y<0 for x,y,z in vals),collision_diff=sum(z!=0 for x,y,z in vals),
                       collision_conflict=sum(x*z<0 for x,y,z in vals))
    rates={}
    for v in ('V1','V2'):
        vals=[]
        for k,y in f['pairs'].items():
            if '-'+v+':' in k:vals.append(y[0]*f['pairs'][k.replace('-'+v+':','-V0:')][0])
        rates[v]=dict(n=len(vals),reversed=vals.count(-1),same=vals.count(1),tied=vals.count(0))
    assert rates['V1']['n']==264 and rates['V2']['n']==66
    cross=list(f['contrast'].values())
    both=[x for k,x in f['rows'].items() if k.endswith(':5')]
    assert len(both)==572
    finish(out,'FREEZE','TRAIN_SEALED_BEFORE_DEV',comparison=stat,N=f['N'],U=f['U'],fixed=RAD,strict=min(RAD,f['U'][1]),
        cell_owners=cells,owner_histogram=dict(Counter(z[0] for z in cells.values())),
        v0_histogram=dict(Counter(z[1] for z in cells.values())),n_complete=len(f['new']),
        full_k5=sum(q[1]==5 for q in f['new']),windows=dict(count),mixed_signals=by,speed=rates,
        interactions=dict(blocks=len(cross),drive_flip=sum(z[1] for z in cross),steer_flip=sum(z[2] for z in cross),
             max_abs_cross=max(abs(z[0]) for z in cross)),safe50=sum(z[8] for z in both),
        terminal=dict(Counter(z[6] for z in both)),quarantine=0,development_decoded=0)
def result(out):
    f,stat=compare(out,'GEOM','MAIN')
    q=load(out/'FREEZE.json')
    old=load(R/'t1148_rank/MASKS.json')
    bad={h for h,b in old.items() if not b[0]}
    assert len(bad)==44 and len(old)==837
    prior=load(R/'t1165_alias_connectivity/INDEPENDENT.json')['findings']['pairs']
    stats={}
    for case,v in f.items():
        rows=v['rows']
        assert rows.keys()==old.keys() and v['lines'].keys()==prior.keys()
        arms=[a for a in rows.values() if len(a)==7]
        assert len(arms)==243 and all(a[1]>=a[5]>=a[6] for a in arms)
        assert all(not z[2] or z[0] and z[1] for d in v['lines'].values() for z in d)
        score=dict(outside=sum(not z[1] for z in rows.values()),max_dist=max(z[0] for z in rows.values()),
               original44_inside=sum(rows[h][1] for h in bad),query_inside=sum(z[3] for z in rows.values()),
               same_step_outside=sum(not z[5] for z in arms),segments_missing=sum(not z[6] for z in arms))
        for k,ix in [('all',0),('external',1)]:
            t=[z[ix] for z in v['lines'].values()]
            rev=[z[ix] for n,z in v['lines'].items() if prior[n][0]==-1]
            assert len(t)==192 and len(rev)==4
            score[k]=dict(straight=sum(z[2] for z in t),missing_endpoint=sum(not all(z[:2]) for z in t),
                           reverse_straight=sum(z[2] for z in rev))
        score['seen_development_support_only']=bool(score['outside']==score['same_step_outside']==score['segments_missing']==0
                                                    and score['query_inside']>=.95*837)
        stats[case]=score
    for key,a in f['U']['rows'].items():
        for b in [f['N']['rows'][key],f['strict']['rows'][key]]:
            assert a[0]<=b[0]+1e-12 and a[1]>=b[1] and a[3]>=b[3]
            if len(a)==7:assert a[5]>=b[5] and a[6]>=b[6]
    finish(out,'RESULT','INDEPENDENT_SUPPORT_COMPARISON_COMPLETE',comparison=stat,stats=stats,
           freeze_hash=sha(out/'FREEZE.json'),actual_cloud_certified_cells=sum(v[0]>0 for v in q['cell_owners'].values()),
           leave_one_family_certified_cells=sum(v[0]==2 for v in q['cell_owners'].values()),
           both_v0_complete=sum(v[1]==2 for v in q['cell_owners'].values()),seen_development=837,original_outside=44,
           original_failure_unchanged=True,training_authorized=False,risk_head='NOT_REVALIDATED',Q='NOT_REVALIDATED',
           direction='UNRESOLVED',independent_layouts='NOT_TESTED')
if __name__=='__main__':
    role=os.environ['STAGE_ROLE']
    (freeze if role=='FREEZE' else result)(start(role))
