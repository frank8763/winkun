"""All groups, including regressions and interaction tables. No prediction or filtering here."""
from t1178_control import *
from t1165_compare import match
import math,numpy as np,statistics
def s(x):return int(x>1e-10)-int(x< -1.e-10)
def errors(v):
    a=np.array(v)
    return dict(n=len(v),mae=float(abs(a).mean()),rmse=float(np.sqrt((a*a).mean())),max=float(abs(a).max()))
def wheel_stats(bank):
    # Absolute errors, all channels and stratified by wheel. Predictions are never selected.
    def diagnose(v):
        assert v.shape in [(572,4,4),(572,3,4)] and np.isfinite(v).all()
        def one(a):
            e=abs(a[:,1:]-a[:,:1])
            return dict(previous=errors(e[:,0].reshape(-1)),current=errors(e[:,1].reshape(-1)),
                pure_rolling=errors(e[:,2].reshape(-1)) if e.shape[1]>2 else None,
                improved=int((e[:,1]<e[:,0]).sum()),regressed=int((e[:,1]>e[:,0]).sum()))
        allw=one(v)
        wheels=[one(v[:,:,i]) for i in range(4)]
        passed=all(allw['current'][p]<allw['previous'][p] for p in ('mae','rmse')) and all(
                u['current']['rmse']<=u['previous']['rmse'] for u in wheels)
        return dict(overall=allw,per_wheel=wheels,passed=passed)
    fields={};spreads={}
    for t in ('5','6'):
        z=np.array([a[t][1:] for a in bank.values()])
        assert z.shape==(572,4,3,4)
        fields[t]={tag:diagnose(z[:,:,i]) for i,tag in enumerate(('omega','planar','rim'))}
        buckets={}
        for n,v in bank.items():buckets.setdefault(v[t][0],[]).append(n)
        variation={h:np.ptp(np.array([bank[n][t][1][0] for n in ids]),axis=0).tolist()
                   for h,ids in buckets.items() if len(ids)>1}
        spreads[t]=dict(histories=len(buckets),repeated=len(variation),ranges=variation,
             largest=max((max(a) for a in variation.values()),default=None),
             incompatible=sum(max(a)>1e-9 for a in variation.values()))
    fields['next']={'omega':diagnose(np.array([x['next'] for x in bank.values()]))}
    return fields,spreads

def run():
    out=start('RESULT');a=load(out/'INDEPENDENT.json');b=load(out/'MAIN.json')
    assert not a['read_main'] and a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=dict(exact=0,numeric=0,max_error=0.,independent=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'))
    for f,n in [(a,'COLD'),(b,'CUDA')]:
        p=out/(n+'_VALUE.json')
        assert sha(p)==f['forecast'] and load(p)==f['findings']['plans']
    match(a['findings'],b['findings'],stat)
    r=b['findings']['rows'];plans=b['findings']['plans']
    assert len(r)==572 and sum(v[0] for v in r.values())==482808
    rates,alias=wheel_stats(b['findings']['wheels'])
    risk={};motion={};tails={}
    for t in ['5','6']:
        groups={};failed={};rear_errors=[]
        for tag,event,full in [('last','rear',True),('early','rear',False),('none','none',True),('front','front',False)]:
            selected=[n for n,(end,c,w) in r.items() if c==event and (end==900)==full]
            assert len(selected)==dict(last=5,early=144,none=379,front=44)[tag]
            wrong=[];role=[];negative=[];miss=[];early=[];competing=[]
            for n in selected:
                end,label,w=r[n];e=w[t];j=end-100*int(t)
                f,h=e['first'];expected=j if label=='rear' else 0
                if h!=expected:wrong.append(n)
                if expected:
                    if h==0:miss.append(n)
                    elif h!=j:early.append(n)
                    if e['last'][1]>0:negative.append(n)
                    if f:competing.append(n)
                if [f,h]!=[j if label=='front' else 0,expected]:role.append(n)
                if tag=='last':tails.setdefault(n,{})[t]=e
            groups[tag]=dict(n=len(selected),exact=len(selected)-len(wrong),all_roles_exact=len(selected)-len(role),
                    no_rear=len(miss),too_early=len(early),miss_on_tick=len(negative),front_on_rear=len(competing))
            failed[tag]=dict(rear_time=wrong,both_roles=role)
        risk[t]=dict(groups=groups,failures=failed,passes_rear=all(x['exact']==x['n'] for x in groups.values()),
                     passes_both=all(x['all_roles_exact']==x['n'] for x in groups.values()))
        keys=['100','200','300']+(['400'] if t=='5' else [])+['pre','end']
        motion[t]={}
        for j in keys:
            rows=[v[2][t]['nodes'][j] for v in r.values() if j in v[2][t]['nodes']]
            m=np.array(rows)
            motion[t][j]={name:errors(a) for name,a in zip(['displacement_m','yaw_rad','steer_rad','spin_rad'],
                [m[:,0],m[:,1],m[:,[2,4]].max(1),m[:,[3,5,6,7]].max(1)])}
        seq=[v[2][t]['du'] for v in r.values()]
        motion[t]['actions']=[dict(drive=errors([u[j][0] for u in seq if len(u)>j]),steer=errors([u[j][1] for u in seq if len(u)>j])) for j in range(1,max(map(len,seq)))]
    pairs=b['findings']['pairs'];assert len(pairs)==858
    ss={k:list(map(s,v[1])) for k,v in pairs.items()}
    assert all(len(z)==9 and z[0]!=0 for z in ss.values())
    def evaluate(ks,target=0,methods=(1,2,7,8)):
        result=dict(n=len(ks))
        for idx in methods:
            d=[pairs[k][1][idx]-pairs[k][1][target] for k in ks]
            result[str(idx)]=dict(**errors(d),correct=sum(ss[k][idx]==ss[k][target]!=0 for k in ks),
                         ties=sum(ss[k][idx]==0 for k in ks))
        return result
    steer=[k for k in pairs if k.endswith(('01','23'))]
    groups=dict(all=evaluate(list(pairs)),steer=evaluate(steer),drive=evaluate([k for k in pairs if k.endswith(('02','13'))]),
                diagonal=evaluate([k for k in pairs if k.endswith(('03','12'))]),progress=evaluate(steer,3,(4,5,6)))
    for z in ('V0','V1','V2'):
        groups[z]=evaluate([k for k in steer if '-'+z+':' in k])
    for same in (True,False):
        groups['same' if same else 'different']=evaluate([k for k in steer if (r[pairs[k][0][0]][0]==r[pairs[k][0][1]][0])==same])
    shifts={};gates={};rev={};timing={}
    for i in (1,2,7,8):
        def both(a,b):return ss[a][0]==ss[a][i] and ss[b][0]==ss[b][i]
        flips=[];false=[];recovered=[];lost=[];still=[];mix=[];change={};speed={}
        for k in steer:
            prior=ss[k][0]==ss[k][1];ok=ss[k][0]==ss[k][i]
            if prior and not ok:lost.append(k)
            if not prior:(recovered if ok else still).append(k)
            if not k.endswith('01'):continue
            h=k[:-2]+'23'
            interaction=[pairs[h][1][j]-pairs[k][1][j] for j in (0,i)]
            mix.append(interaction);change[k[:-3]]=interaction
            if ss[k][0]!=ss[h][0]:flips.append([k,h,both(k,h)])
            elif ss[k][i]*ss[h][i]<0:false.append(k)
        assert len(flips)==23 and len(mix)==143 and len(recovered)+len(still)==91
        rev[str(i)]=dict(both=sum(z[2] for z in flips),spurious=len(false),interaction=errors([y-x for x,y in mix]),
                 sign=sum(s(x)*s(y)>0 for x,y in mix),groups=len(mix),rows=change,flips=flips,false=false)
        for v in ('V1','V2'):
            for flip in (False,True):
                subset=[]
                for k in pairs:
                    if '-'+v+':' not in k:continue
                    h=k.replace('-'+v+':','-V0:')
                    if (ss[k][0]!=ss[h][0])==flip:subset.append(both(k,h))
                speed[v+('_reverse' if flip else '_same')]=[sum(subset),len(subset)]
        shifts[str(i)]=dict(fixed=recovered,lost=lost,still_wrong=still,speed=speed)
        if i in (7,8):
            p=groups['progress']
            gates[str(i)]=dict(steer=groups['steer'][str(i)]['correct']>=272,total=groups['all'][str(i)]['correct']>=816,
                       drive=groups['drive'][str(i)]['correct']>=284,diagonal=groups['diagonal'][str(i)]['correct']>=283,
                       progress_direction=p['6']['correct']>234,progress_err=all(p['6'][v]<p['5'][v] for v in ['mae','rmse']),
                       interactions=all(row[2] for row in flips) and not false,
                       speed=all(0<x==y for x,y in speed.values()))
    d=[plan[0]-r[n][0]+500 for n,plan in plans.items()]
    timing=dict(exact=d.count(0),**errors(d))
    assert [groups['steer'][idx]['correct'] for idx in ['1','2']]==[195,231] and groups['progress']['5']['correct']==234
    terms="progress heading_motion distance step success collision proximity smoothness near_goal_speed stalled".split()
    breakdown={}
    for key in steer:
        names,values,predicted,piece,truth=pairs[key]
        err=[x-y for x,y in zip(predicted,truth)]
        assert abs(sum(truth)-values[0])<1e-9 and abs(sum(predicted)-values[8])<1e-9
        if ss[key][8]!=ss[key][0]:
            breakdown[key]=dict(largest=terms[max(range(10),key=lambda j:abs(err[j]))],residual=err,
                actual=values[0],estimated=values[8],duration=[r[n][0]-500 for n in names],
                predicted_duration=[plans[n][0] for n in names])
    # Paired evaluation against the sealed seven-coordinate forecast.
    section=b['findings']['segments'];pairwise=b['findings']['paired']
    assert set(section)==set(steer) and set(pairwise)==set(r)
    assert all([s(x) for x in raw]==sign for raw,sign in section.values())
    def correct(k,ref,j):
        signs=section[k][1]
        return signs[ref]*signs[j]>0
    def split_metrics(ref,j,keys):
        return dict(**errors([section[k][0][j]-section[k][0][ref] for k in keys]),
                    correct=sum(correct(k,ref,j) for k in keys))
    def differences(ref,old,new):
        out={}
        for good1,good2,label in [(0,0,'unfixed'),(0,1,'recovered'),(1,0,'lost'),(1,1,'kept')]:
            out[label]=[k for k in steer if correct(k,ref,old)==good1 and correct(k,ref,new)==good2]
        out['before']=split_metrics(ref,old,steer)
        out['after']=split_metrics(ref,new,steer)
        return out
    transition={label:differences(*idx) for label,idx in [('H',(0,2,4)),('C',(1,3,5)),('Q',(6,7,8)),('ten',(6,9,10))]}
    assert transition['Q']['before']['correct']==247 and transition['C']['before']['correct']==218
    oldprogress=load(R/'t1179_ego_score/RESULT.json')['groups']['progress']['6']
    prev82=load(R/'t1182_visible_score/RESULT.json')
    progress82=prev82['groups']['progress']['6']
    assert oldprogress['correct']==241 and progress82['correct']==252
    focus=prev82['transition']['Q']['lost']
    assert len(set(focus))==len(focus)==19
    tracked={}
    for k in sorted(focus):
        row=section[k][0]
        assert not correct(k,6,7)
        tracked[k]=dict(arms=pairs[k][0],truth=row[6],old=row[7],new=row[8],
            recovered=correct(k,6,8),before_C=row[3]-row[1],after_C=row[5]-row[1],
            before_C_direction=correct(k,1,3),after_C_direction=correct(k,1,5))
    assert sum(int(x['recovered']) for x in tracked.values())==len(set(focus)&set(transition['Q']['recovered']))
    continuation=transition['C']
    for code,threshold in [('7',[284,283]),('8',[285,285])]:
        g=gates[code]
        g.update(drive=groups['drive'][code]['correct']>=threshold[0],diagonal=groups['diagonal'][code]['correct']>=threshold[1],
            progress_direction=groups['progress']['6']['correct']>progress82['correct'],
            progress_err=all(groups['progress']['6'][j]<min(oldprogress[j],progress82[j]) for j in ('mae','rmse')),
            continuation_sign=continuation['after']['correct']>continuation['before']['correct'],
            continuation_err=all(continuation['after'][j]<min(continuation['before'][j],prev82['transition']['C']['before'][j]) for j in ('mae','rmse')))
    gates['7']['nineteen']=all(row['recovered'] for row in tracked.values()) and not transition['Q']['lost']
    correction={};test_motion={}
    for k in ['5','6']:
        sample=[n for n in r if r[n][0]>100*(int(k)+1)]
        assert len(sample)=={'5':572,'6':512}[k]
        correction[k]={}
        for stage,index in [('100',3),('pre',4)]:
            block=np.array([[x[index] for x in pairwise[n][k]] for n in sample])
            assert block.shape==(len(sample),2,4)
            old,new=block.mean(0)
            key=k+'_'+stage
            test_motion[key]=[bool(j<i if pos<2 else j<=i) for pos,(i,j) in enumerate(zip(old,new))]
            correction[k][stage]=dict(n=len(sample),before=old.tolist(),after=new.tolist(),
                improved=(block[:,1]<block[:,0]).sum(0).tolist(),regressed=(block[:,1]>block[:,0]).sum(0).tolist())
    selected=['T1097-F0062-V1-B1107','T1097-F0062-V1-B1128','T1097-F0023-V1-B1151','T1097-F0023-V1-B1172','T1097-F0023-V1-B1021']
    compare_rear={};details={};invalid=[]
    for n,(end,c,_) in r.items():
        old,new=pairwise[n]['6'];want=end-600 if c=='rear' else 0
        key=('kept' if old[0]==want else 'recovered') if new[0]==want else ('lost' if old[0]==want else 'unfixed')
        compare_rear.setdefault(key,[]).append(n)
        if n in selected or key!='kept' or (end==900 and c=='rear'):
            details[n]=dict(label=c,target=want,previous=old,current=new,change=key)
        if c=='none' and new[0]:invalid.append(n)
    assert all(x in details for x in selected)
    assert sum(len(compare_rear.get(k,[])) for k in ['unfixed','recovered'])==10
    pos=max((pairwise[n]['6'][1][1],n) for n in r if r[n][0:2]==[900,'rear'])
    neg=min((pairwise[n]['6'][1][2],n) for n in r if r[n][1]=='none')
    necessary=dict(largest_terminal_positive_gap=pos,smallest_complete_negative_gap=neg,
                   incompatible=pos[0]>=neg[0])
    terminal_groups=risk['6']['groups']
    eligibility=dict(wheels=all(v['passed'] for items in rates.values() for v in items.values()),both_people=risk['6']['passes_both'],rear=risk['6']['passes_rear'],
                    paired_motion=all(all(v) for v in test_motion.values()),Q=all(gates['7'].values()),ten=all(gates['8'].values()))
    assert all(s(v[1][7])==ss[k][7] for k,v in pairs.items())
    finish(out,'RESULT','TRAIN_DIAGNOSTIC_ACTOR_NO_GO',comparison=stat,methods={'1':'original','2':'transfer','7':'progress_only','8':'dense'},
           wheel_stats=rates,history_spread=alias,tracked_nineteen=tracked,transition=transition,matched_motion=correction,motion_tests=test_motion,
           compare_rear=compare_rear,changed_rear=details,negative_false_alarms=invalid,necessary=necessary,eligibility=eligibility,
           dense_errors=breakdown,risk=risk,tails=tails,motion=motion,groups=groups,interaction=rev,changes=shifts,timing=timing,gates=gates,
           physics=0,policy_queries=0,train_only=True,training_authorized=False,original_models_unchanged=True,
           direction='UNRESOLVED',development_decoded=0,gradient='NOT_TESTED',unseen_layouts='NOT_TESTED')
if __name__=='__main__':run()
