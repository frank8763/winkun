"""T1200-S immutable archive boundaries and synthetic interface tests."""
from t1178_control import *
from t1165_compare import match
from t1192s_register import partition
import itertools, math
F=R/'t1200_gap_channels'
G=R/'t1196_remainder_event'
H=R/'t1198_beat_attitude'
Y=R/'t1199_tail_yaw'
SIDES=('01','02','03','12','13','23')
BOUNDS=dict(MiB=32,physics=0,policy_queries=0,train_only=True,decision=5,frames_read=0,
    arms=572,blocks=143,steer=286,pairs=858,tie=1e-10,compare=1e-9,ticks_per_route=0,
    max_new_projections=0,max_new_bounds=0,max_new_forecasts=0,archived_masks=8,
    archived_events_per_route=4576,ranking_per_field_per_endpoint=1895,valid_for_gates=False)
SIZES=dict(all=286,low=143,high=143,current_wrong=48,correct=238,prior_correct=247,
    protected242=242,correct248=248,focus=19,focus_persistent=9,seven=7,other=279,
    remain3=3,recover35=35,drive=286,diagonal=286,total=858,lost=29,fixed=20,harmed=12,excluded=6,lost8=8)
def budget(d):
    assert d['arms']==d['blocks']*4 and d['pairs']==6*d['blocks'] and d['steer']==2*d['blocks']
    assert d['arms']*8==d['archived_events_per_route'] and 5*379==d['ranking_per_field_per_endpoint']
    assert all(d[k]==0 for k in ['physics','policy_queries','frames_read','ticks_per_route','max_new_projections','max_new_bounds','max_new_forecasts'])
    assert d['MiB']==32 and d['tie']==1e-10 and d['compare']==1e-9
def schema(v):
    assert 'event' in v and 'values' in v and len(v['event'])==8 and len(v['values'])==5
    assert all(len(x)==8 for x in v['values']) and all(len(x)==2 for x in v['event'])
    assert all(v['event'][j][0] in ['none','front','rear','both'] for j in range(8))
    assert all((e=='none' and t==0) or (e!='none' and 1<=t<=400) for e,t in v['event'])
def roster(keys,universe):
    assert type(keys) is list and keys and len(keys)==len(set(keys)) and set(keys)<=universe
def synthetic():
    budget(BOUNDS)
    example=dict(event=[['none',0]]*7+[['rear',400]],values=[[1.]*8 for _ in range(5)])
    schema(example);roster(['a'],{'a'})
    for fn,args in [(budget,(dict(BOUNDS,max_new_projections=228800),)),(schema,({'before':[],'after':[]},)),
           (roster,({'n':1},{'a'})),(roster,(['a','a'],{'a'})),(roster,([],{'a'})),(roster,(['b'],{'a'}))]:
        try:fn(*args)
        except AssertionError:continue
        raise AssertionError('invalid synthetic interface accepted')
    return 6
def compare(a,b):
    stat=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,stat);return stat
def frozen(out,role):
    assert not (out/'CHECK_START.json').exists() and not (out/'INDEPENDENT_START.json').exists()
    assert (out/'COLD5.json').exists()==(role=='MAIN5')
    reg=load(out/'REGISTRATION.json');budget(reg['details'])
    doc=load(F/(role+'.json'));gate=load(F/'CHECK.json')
    assert not doc['labels_read'] and not gate['labels_read'] and doc['status']=='CHANNELS_LOCKED'
    assert doc['fields']==['last_front','last_rear','min_front','min_rear','collision']
    assert doc['channels']==['position','yaw','spin']
    pins={**doc['sources'],**doc['arrays'],rel(F/(role+'.json')):sha(F/(role+'.json'))}
    assert all(gate['snapshot'][k]==reg['pins'][k]==h for k,h in pins.items());verify(pins)
    a=doc['arms'];b=gate['blocks'];fold=reg['source']['fold']
    assert doc['order']==sorted(a)==sorted(fold)==sorted(n for arm in b.values() for n in arm)
    assert len(b)==143 and len(a)==572 and all(len(ns)==4 for ns in b.values())
    assert all(len({(a[n]['history'],a[n]['fold']) for n in ns})==1 for ns in b.values())
    assert all(fold[n]==r['fold'] for n,r in a.items())
    for r in a.values():schema(r)
    return a,b,pins
def emit(out,tag,rows,pins,device):
    assert len(rows)==572
    finish(out,tag,'ARCHIVE_VIEW_ONLY',device=device,labels_read=False,snapshot=pins,rows=rows,
        new_projections=0,new_forecasts=0,new_bounds=0,archived_events=4576)
def opened(out,role):
    gate=load(out/'CHECK.json')
    assert gate['status']=='ARCHIVE_INPUTS_SEALED' and not gate['labels_read']
    verify(gate['snapshot'])
    assert gate['wall_ns']<load(out/(role+'_START.json'))['wall_ns']
    if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
    else:assert role=='MAIN' and (out/'INDEPENDENT.json').is_file()
    tag='COLD5' if role=='INDEPENDENT' else 'MAIN5'
    view=load(out/(tag+'.json'))['rows'];doc=load(F/(role+'.json'))
    assert doc['gate']==sha(F/'CHECK.json') and doc['status']=='ATTRIBUTION_CHECKED'
    data=doc['findings'];a,p,i=[data[k] for k in ['arms','pairs','inter']]
    b=gate['blocks']
    assert set(view)==set(a) and set(i)==set(b) and set(p)=={k+':'+s for k in b for s in SIDES}
    frozen_arms=load(F/(tag+'.json'))['arms']
    for n,r in a.items():
        assert all(r[k]==v for k,v in frozen_arms[n].items())
        assert r['actual'] in ('none','rear','front') and 0<r['T']<=400
        assert r['target']==(0 if r['actual']=='none' else r['T'])
        assert r['received_B']==(-12. if r['target'] else 0.)
        assert all(r['lower'][j]<=r['bound'][j]<=min(r['at'][j]) for j in [0,1])
    g=load(G/'RESULT.json');h=load(H/'RESULT.json')['summary']['groups']
    for ls in [*g['groups'].values(),g['seven'],h['all']['wrong'],h['recover35']['wrong'],h['remain3']['wrong']]:
        roster(ls,set(p))
    return a,p,i,b,g,h,view
def done(out,role,result):
    groups=result['membership'];allkeys=set(groups['total'])
    for k,ls in groups.items():
        roster(ls,allkeys)
        if k in SIZES:assert len(ls)==SIZES[k],k
    assert set(SIZES)<=set(groups)
    assert all(len(set(groups[k]) - set(groups['all']))==0 for k in groups if k not in ('drive','total','diagonal'))
    assert set(groups['focus_persistent'])<=set(groups['focus'])
    assert len(result['flips'])==23 and len(result['arms'])==572 and len(result['pairs'])==858
    finish(out,role,'DESCRIPTIVE_AUDIT_ONLY',gate=sha(out/'CHECK.json'),read_other=False,
        supplementary_only=True,valid_for_gates=False,findings=result)
