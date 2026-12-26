"""T1187 adjudication. No alternate scores, forecast splicing, or parameter selection."""
from t1178_control import *
from t1165_compare import match
import math
from collections import Counter
import numpy as np

def sign(x):return int(x>1e-10)-int(x< -1e-10)
def leader(x):return max(range(len(x)),key=lambda j:abs(x[j]))
def norm(x):return math.sqrt(math.fsum(z*z for z in x)/len(x)) if x else None
def pair_metrics(data):
    # Each key has [observed delta, forecast delta, error, longitudinal, lateral,
    # heading, inherited offset, goal, logged reward remainder] in each period.
    def shape(v):
        assert all(abs(row[1]-row[0]-row[2])<=1e-9 and abs(sum(row[3:])-row[2])<=1e-9 for row in v)
        good=[row for row in v if sign(row[0])]
        dominant=Counter(leader(z[3:]) for z in v if max(map(abs,z[3:]))>1e-10)
        return dict(eligible=len(good),correct=sum(sign(r[1])==sign(r[0]) for r in good),zero_actual=len(v)-len(good),
            rms=[norm([r[j] for r in v]) for j in range(2,9)],dominant=[dominant[i] for i in range(6)],
            negligible=len(v)-sum(dominant.values()))
    early=[x[0] for x in data];late=[x[1] for x in data]
    total=[[a+b for a,b in zip(u,v)] for u,v in data]
    parts=[math.fsum(r[2]**2 for r in rows) for rows in [early,late,total]]
    joint=math.fsum(2*a[2]*b[2] for a,b in data)
    assert abs(parts[2]-parts[0]-parts[1]-joint)<=1e-9
    diff=[sign(abs(a[2])-abs(b[2])) for a,b in data]
    return dict(n=len(data),E=shape(early),L=shape(late),total=shape(total),larger=[diff.count(i) for i in (1,-1,0)],
                sse=parts[:2]+[joint,parts[-1]])

def summary(f,subsets,blocks):
    pairs=f['pairs'];inter=f['inter'];arms=f['arms']
    group={tag:[pair_metrics([pairs[k][1][v] for k in sorted(keys)]) for v in [0,1]] for tag,keys in subsets.items()}
    mix={tag:[pair_metrics([inter[k][v] for k in sorted(keys)]) for v in [0,1]] for tag,keys in blocks.items()}
    delta={}
    for tag,keys in subsets.items():
        z={}
        for j,title in enumerate(['E','L','full']):
            dif=[]
            for k in sorted(keys):
                row=pairs[k][1]
                if j==1 and not any(arms[n]['steps']>100 for n in pairs[k][0]):continue
                dif.append([x[j][2] if j<2 else x[0][2]+x[1][2] for x in row])
            z[title]=dict(n=len(dif),smaller=sum(abs(b)<abs(a) for a,b in dif),
                 squared_change=math.fsum(b*b-a*a for a,b in dif))
        delta[tag]=z
    motion={}
    for j,name in enumerate(('E','L')):
        good=[a for a in arms.values() if a['motion'][0][j]]
        motion[name]=dict(n=len(good),rms=[[norm([r['motion'][v][j][i] for r in good]) for i in range(8,14)] for v in (0,1)])
    risk={};outliers=set()
    for role,name in enumerate(['front','rear']):
        def expected(a):return a['steps'] if a['event']==name else 0
        failures=[[n for n,a in arms.items() if a['near'][j][role][0]!=expected(a)] for j in range(3)]
        outliers.update(w for group0 in failures for w in group0)
        def sections(v,b,which):
            rows=[];same=[];part=[];times=[];zparts=[];pparts=[]
            for a in arms.values():
                if not a['attr'][v][role][b]:continue
                item=a['attr'][v][role][b][which]
                t,a1,avg,shift,lo,hi,pz,pp=item
                z=a['near'][0][role][1][b];p=a['near'][1+v][role][1][b]
                diff=p[2]-z[2] if which==0 else p[4]-z[4]
                assert max(abs(sum(x)+shift-diff) for x in [t,a1,avg])<=1e-9
                assert abs(hi-lo+shift-diff)<=1e-9
                assert max(abs(c-(x+y)*.5) for x,y,c in zip(t,a1,avg))<=1e-9
                same.append(abs(diff));rows.append(item)
                part.append(int(pz!=pp));times.append(int(p[0]!=z[0]))
                zparts.append(z[1] if which==0 else z[3]);pparts.append(p[1] if which==0 else p[3])
            components=[x[2]+[x[3]] for x in rows]
            winner=Counter(leader(c) for c in components if max(map(abs,c))>1e-10)
            def counts(q):return [q.count(p) for p in [23,29,31,25,27]]
            return dict(n=len(rows),mae=math.fsum(same)/len(same),rms=norm(same),max_abs=max(same),
                different_part_same_step=sum(part),different_nearest_step=sum(times) if which==0 else None,
                true_parts=counts(zparts),predicted_parts=counts(pparts),
                dominant=[winner[i] for i in range(6)],negligible=len(rows)-sum(winner.values()),
                component_rms=[norm([r[j] for r in components]) for j in range(6)],
                max_order_gap=max(abs(y-x) for row in rows for x,y in zip(row[0],row[1])))
        risk[name]=dict(failures=failures,counts=list(map(len,failures)),by_segment={
            title:[sections(v,b,which) for v in (0,1)] for title,b,which in [('E_min',0,0),('E_end',0,1),('L_min',1,0),('L_end',1,1)]})
    return dict(groups=group,interactions=mix,motion=motion,risk=risk,delta=delta),outliers

def run():
    out=start('RESULT')
    a,b=[load(out/(name+'.json')) for name in ['INDEPENDENT','MAIN']]
    assert a['read_main'] is False and a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    for k,j in [('COLD',a),('CUDA',b)]:assert sha(out/(k+'_FRAME.json'))==j['frame_hash']
    stat=dict(exact=0,numeric=0,max_error=0.,independent=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'))
    f=b['findings']
    match(a['findings'],f,stat)
    assert (len(f['arms']),len(f['pairs']),len(f['inter']),f['ticks'],f['steps'],f['paths'])==(572,286,143,482808,139608,837648)
    assert f['hybrids']==(572+512)*2*2*2*8 and len({z['hist'] for z in f['arms'].values()})==72
    prior=load(R/'t1186_wheel_tail/RESULT.json');prev=load(R/'t1185_wheel_score/RESULT.json')
    groups={k:set(prior['groups'][k]['keys']) for k in ['all','current_wrong','lost','fixed','focus','focus_persistent','both_exact','either_off']}
    assert groups['all']==set(f['pairs']) and [len(z) for z in groups.values()]==[286,48,29,20,19,9,265,21]
    assert sorted(n for row in f['pairs'].values() for n in row[0])==sorted(f['arms'])
    for i,label in enumerate(['neither_L','one_L','both_L']):
        groups[label]={k for k,(ns,lines) in f['pairs'].items() if sum(f['arms'][n]['steps']>100 for n in ns)==i}
    assert sum(len(groups[k]) for k in ['neither_L','one_L','both_L'])==286
    blocks={k:set(z['keys']) for k,z in prior['interactions']['1'].items()}
    assert blocks['all']==set(f['inter']) and len(blocks['true'])==23
    for g,values in f['inter'].items():
        l,r=[np.array(f['pairs'][g+s][1]) for s in (':01',':23')]
        assert np.max(abs(r-l-np.asarray(values)))<=1e-9
    u,fa=summary(a['findings'],groups,blocks)
    v,fb=summary(f,groups,blocks)
    check=dict(exact=0,numeric=0,max_error=0.)
    match(u,v,check);assert fa==fb
    for tag in prior['groups']:
        if tag not in groups:continue
        for j in (0,1):
            result=v['groups'][tag][j];ref=prior['groups'][tag]['stats'][1]
            assert abs(result['sse'][-1]-ref[2][3+j])<=1e-9
            assert result['total']['correct']==ref[1][2+j]
    for tag,values in v['interactions'].items():
        for j,values_j in enumerate(values):
            assert abs(values_j['sse'][-1]-prior['interactions']['1'][tag]['stats'][2][3+j])<=1e-9
    assert set(v['risk']['rear']['failures'][2])==set(prior['rear_five'])
    assert set(v['risk']['front']['failures'][2])==set(n for tag,r in prev['risk']['6']['failures'].items()
                for n in r['both_roles'] if f['arms'][n]['near'][2][0][0]!=(f['arms'][n]['steps'] if f['arms'][n]['event']=='front' else 0))
    focus=sorted(fb|set(prior['rear']))
    assert all(n in focus for n in ['T1097-F0062-V1-B1128','T1097-F0023-V1-B1021','T1097-F0023-V1-B1172','T1097-F0062-V1-B1107','T1097-F0023-V1-B1151'])
    lookup={n:k for k,y in f['pairs'].items() for n in y[0]}
    case={n:dict(pair=lookup[n],**f['arms'][n]) for n in focus}
    finish(out,'RESULT','SEGMENT_ATTRIBUTION_ACTOR_NO_GO',comparison=stat,summary_check=check,summary=v,
        cases=case,groups={k:sorted(z) for k,z in groups.items()},blocks={k:sorted(z) for k,z in blocks.items()},
        train_only=True,physics=0,policy_queries=0,new_forecasts=0,steps=f['steps'],hybrids=f['hybrids'],
        person_times=f['paths'],training_authorized=False,development_decoded=0,prior_eligibility=prev['eligibility'],
        original_score_unchanged=True,unseen_layouts='NOT_TESTED',direction='UNRESOLVED',whole_run_50mm='NOT_PASSED')
if __name__=='__main__':run()
